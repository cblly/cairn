"""Staying out of the way on someone's computer.

`Manners` decides when work may run: on mains power, while nobody is using the machine, within
chosen hours and a daily limit. It also rests between training segments, so that even while working
only a share of the time is used, and lowers the process priority so that anything else goes first.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


class Interrupted(Exception):
    """The computer is needed, or the program is stopping: drop the work in hand."""


# ------------------------------------------------------------------ asking the system


def on_battery() -> bool | None:
    """None if the system does not say; desktops usually do not."""
    try:
        if sys.platform == "win32":

            class Status(ctypes.Structure):
                _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                            ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]

            s = Status()
            if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)) or s.ac not in (0, 1):
                return None
            return s.ac == 0
        if sys.platform == "darwin":
            out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
            return "Battery Power" in out if out else None
        mains = [p for p in Path("/sys/class/power_supply").glob("*/online")]
        return None if not mains else not any(p.read_text().strip() == "1" for p in mains)
    except (OSError, AttributeError, subprocess.SubprocessError):
        return None


def idle_seconds() -> float | None:
    """Seconds since the last key press or mouse move. None where that cannot be known."""
    try:
        if sys.platform == "win32":

            class LastInput(ctypes.Structure):
                _fields_ = [("size", ctypes.c_uint), ("time", ctypes.c_uint)]

            info = LastInput(ctypes.sizeof(LastInput), 0)
            if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
                return None
            return ((ctypes.windll.kernel32.GetTickCount() - info.time) & 0xFFFFFFFF) / 1000
        if sys.platform == "darwin":
            out = subprocess.run(["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, timeout=5).stdout
            m = re.search(r'"HIDIdleTime" = (\d+)', out)
            return int(m.group(1)) / 1e9 if m else None
        out = subprocess.run(["xprintidle"], capture_output=True, text=True, timeout=5).stdout
        return int(out) / 1000 if out.strip().isdigit() else None
    except (OSError, AttributeError, subprocess.SubprocessError):
        return None


def lower_priority() -> None:
    """Everything else on the machine goes first."""
    try:
        if sys.platform == "win32":
            idle_class = 0x40
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), idle_class)
        else:
            os.nice(19)
    except (OSError, AttributeError):
        pass


def parse_hours(text: str) -> tuple[int, int]:
    """'22-7' means from 22:00 to 07:00."""
    m = re.fullmatch(r"(\d{1,2})-(\d{1,2})", text.strip())
    if not m or not all(0 <= int(h) <= 24 for h in m.groups()) or int(m[1]) % 24 == int(m[2]) % 24:
        raise ValueError("hours must look like 22-7")
    return int(m[1]) % 24, int(m[2]) % 24


# ------------------------------------------------------------------ the rules


@dataclass(frozen=True)
class Rules:
    share: int = 50  # percent of the time to work, while allowed to work at all
    idle_minutes: float = 5.0  # 0: also while the computer is in use
    battery: bool = False  # allow running on battery
    hours: tuple[int, int] | None = None
    daily_minutes: float = 0.0  # 0: no limit

    def __post_init__(self) -> None:
        if not 1 <= self.share <= 100:
            raise ValueError("share must be from 1 to 100 percent")
        if self.idle_minutes < 0 or self.daily_minutes < 0:
            raise ValueError("minutes cannot be negative")


class Manners:
    def __init__(
        self,
        rules: Rules,
        *,
        used_today: float = 0.0,
        battery: Callable[[], bool | None] = on_battery,
        idle: Callable[[], float | None] = idle_seconds,
        now: Callable[[], datetime] = datetime.now,
        clock: Callable[[], float] = time.monotonic,
        give_up_after: float = 30.0,
    ) -> None:
        self.rules = rules
        self.worked = 0.0  # seconds, this session
        self._today = (now().date(), used_today)
        self._battery, self._idle, self._now, self._clock = battery, idle, now, clock
        self._give_up = give_up_after
        self._since: float | None = None
        self.stop = threading.Event()

    @property
    def used_today(self) -> float:
        day, used = self._today
        return used if day == self._now().date() else 0.0

    def blocked(self) -> str:
        """Why no work may run now, in plain words. Empty if it may."""
        r = self.rules
        if not r.battery and self._battery():
            return "running on battery"
        if r.idle_minutes:
            idle = self._idle()
            if idle is not None and idle < r.idle_minutes * 60:
                return "the computer is in use"
        if r.hours:
            start, end = r.hours
            h = self._now().hour
            if not (start <= h < end if start < end else h >= start or h < end):
                return f"outside the chosen hours ({start}:00 to {end}:00)"
        if r.daily_minutes and self.used_today >= r.daily_minutes * 60:
            return "today's limit is reached"
        return ""

    def begin(self) -> None:
        self._since = self._clock()

    def breathe(self) -> None:
        """Call between pieces of work. Counts the time used, rests, and gives way if needed."""
        t = self._clock()
        spent = t - self._since if self._since is not None else 0.0
        self.worked += spent
        self._today = (self._now().date(), self.used_today + spent)
        rest = spent * (100 - self.rules.share) / self.rules.share
        if self.stop.wait(min(rest, 60.0)):
            raise Interrupted("stopping")
        waited = 0.0
        while why := self.blocked():
            if waited >= self._give_up:
                raise Interrupted(why)
            if self.stop.wait(1.0):
                raise Interrupted("stopping")
            waited += 1.0
        self._since = self._clock()
