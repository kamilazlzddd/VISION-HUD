# -*- coding: utf-8 -*-
"""
VISION HUD — Game & Anti-Cheat Window Guard
==============================================
Mandatory safety layer: monitors the foreground Windows window
(title, HWND, PID, dimensions, fullscreen state) and active processes
against the protected process list.

Strictly uses standard Windows desktop APIs (user32 + psutil).
Never touches game memory, DirectX hooks, injection, or anti-cheat drivers.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Set

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    psutil = None  # type: ignore
    _HAS_PSUTIL = False

logger = logging.getLogger("vision_hud.window_guard")

_ANTI_CHEAT_PROCESSES: Set[str] = {
    "easyanticheat.exe",
    "battleye.exe",
    "beservice.exe",
    "vgc.exe",
    "anticheatexpert.exe",
    "faceit.exe",
}


class GuardStatus:
    """Canonical safety status constants."""
    SAFE = "SAFE"
    GAME_DETECTED = "GAME_DETECTED"
    GAME_PROCESS_DETECTED = "GAME_PROCESS_DETECTED"
    ANTI_CHEAT_DETECTED = "ANTI_CHEAT_DETECTED"
    FULLSCREEN_GAME_DETECTED = "FULLSCREEN_GAME_DETECTED"
    ANALYTICS_PAUSED = "ANALYTICS_PAUSED"


class WindowGuard:
    """Polls active Windows state and triggers callbacks on transitions."""

    def __init__(
        self,
        protected_processes: Optional[Iterable[str]] = None,
        check_interval: float = 0.5,
    ) -> None:
        self._lock = threading.RLock()
        self._protected_processes: Set[str] = {
            str(p).strip().lower() for p in (protected_processes or []) if str(p).strip()
        }
        self._check_interval = max(0.1, float(check_interval))

        self._status: str = GuardStatus.SAFE
        self._detected_process: str = ""
        self._detected_pid: int = 0
        self._detected_title: str = ""
        self._is_fullscreen: bool = False
        self._window_rect: tuple = (0, 0, 0, 0)

        self._callbacks: List[Callable[[str, dict], None]] = []
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._enabled: bool = True

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._running.set()
        self._thread = threading.Thread(
            target=self._monitor_loop, name="WindowGuardThread", daemon=True
        )
        self._thread.start()
        logger.info("WindowGuard started (interval=%.2fs).", self._check_interval)

    def stop(self) -> None:
        self._running.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        logger.info("WindowGuard stopped.")

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    def register_callback(self, callback: Callable[[str, dict], None]) -> None:
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

    def add_protected_process(self, name: str) -> None:
        clean = name.strip().lower()
        if clean:
            with self._lock:
                self._protected_processes.add(clean)

    def remove_protected_process(self, name: str) -> None:
        clean = name.strip().lower()
        with self._lock:
            self._protected_processes.discard(clean)

    def set_protected_processes(self, names: Iterable[str]) -> None:
        with self._lock:
            self._protected_processes = {
                str(n).strip().lower() for n in names if str(n).strip()
            }

    def is_safe(self) -> bool:
        with self._lock:
            return self._status == GuardStatus.SAFE

    def get_status(self) -> str:
        with self._lock:
            return self._status

    def get_detected_info(self) -> Dict[str, object]:
        with self._lock:
            return {
                "status": self._status,
                "process_name": self._detected_process,
                "pid": self._detected_pid,
                "window_title": self._detected_title,
                "is_fullscreen": self._is_fullscreen,
                "window_rect": self._window_rect,
            }

    def _monitor_loop(self) -> None:
        prev_status = GuardStatus.SAFE
        while self._running.is_set():
            with self._lock:
                enabled = self._enabled
                protected = set(self._protected_processes)

            if not enabled:
                new_status = GuardStatus.SAFE
                info = {
                    "process_name": "",
                    "pid": 0,
                    "window_title": "",
                    "is_fullscreen": False,
                    "window_rect": (0, 0, 0, 0),
                }
            else:
                new_status, info = self._evaluate(protected)

            with self._lock:
                self._status = new_status
                self._detected_process = str(info["process_name"])
                self._detected_pid = int(info["pid"])
                self._detected_title = str(info["window_title"])
                self._is_fullscreen = bool(info["is_fullscreen"])
                self._window_rect = tuple(info["window_rect"])
                callbacks = list(self._callbacks)

            if new_status != prev_status:
                for cb in callbacks:
                    try:
                        cb(new_status, info)
                    except Exception as exc:
                        logger.warning("WindowGuard callback error: %s", exc)
                prev_status = new_status

            time.sleep(self._check_interval)

    def _evaluate(self, protected: Set[str]) -> tuple[str, Dict[str, object]]:
        empty_info: Dict[str, object] = {
            "process_name": "",
            "pid": 0,
            "window_title": "",
            "is_fullscreen": False,
            "window_rect": (0, 0, 0, 0),
        }

        # 1. Inspect foreground window via standard Windows API
        fg = self._get_foreground_window_info()
        if fg is not None:
            proc_lower = fg["process_name"].lower()
            if proc_lower in _ANTI_CHEAT_PROCESSES:
                return GuardStatus.ANTI_CHEAT_DETECTED, fg
            if proc_lower in protected:
                status = (
                    GuardStatus.FULLSCREEN_GAME_DETECTED
                    if fg["is_fullscreen"]
                    else GuardStatus.GAME_DETECTED
                )
                return status, fg

        # 2. Scan running processes for protected games or anti-cheat services
        if _HAS_PSUTIL:
            try:
                for proc in psutil.process_iter(["pid", "name"]):
                    raw_name = proc.info.get("name") or ""
                    lower_name = raw_name.lower()
                    if lower_name in _ANTI_CHEAT_PROCESSES:
                        return GuardStatus.ANTI_CHEAT_DETECTED, {
                            "process_name": raw_name,
                            "pid": proc.info.get("pid") or 0,
                            "window_title": "",
                            "is_fullscreen": False,
                            "window_rect": (0, 0, 0, 0),
                        }
                    if lower_name in protected:
                        return GuardStatus.GAME_PROCESS_DETECTED, {
                            "process_name": raw_name,
                            "pid": proc.info.get("pid") or 0,
                            "window_title": "",
                            "is_fullscreen": False,
                            "window_rect": (0, 0, 0, 0),
                        }
            except Exception as exc:
                logger.debug("Process scan error: %s", exc)

        return GuardStatus.SAFE, empty_info

    @staticmethod
    def _get_foreground_window_info() -> Optional[Dict[str, object]]:
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return None

            pid_dword = ctypes.wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_dword))
            pid = int(pid_dword.value)

            title_buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, title_buf, 256)

            rect = ctypes.wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            sm_cx = user32.GetSystemMetrics(0)
            sm_cy = user32.GetSystemMetrics(1)
            is_fs = (
                rect.left <= 0
                and rect.top <= 0
                and rect.right >= sm_cx
                and rect.bottom >= sm_cy
            )

            proc_name = ""
            if pid > 0 and _HAS_PSUTIL:
                try:
                    proc_name = psutil.Process(pid).name()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    proc_name = ""

            return {
                "hwnd": int(hwnd),
                "pid": pid,
                "process_name": proc_name,
                "window_title": title_buf.value,
                "is_fullscreen": is_fs,
                "window_rect": (rect.left, rect.top, rect.right, rect.bottom),
            }
        except Exception:
            return None
