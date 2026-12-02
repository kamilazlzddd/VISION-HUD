# -*- coding: utf-8 -*-
"""
VISION HUD — Multi-Source Capture Engine
==========================================
Supports:
- Desktop Screen / Multi-Monitor / ROI via MSS
- Live Webcam via OpenCV VideoCapture
- Local Video File playback via OpenCV VideoCapture

Maintains a latest-frame queue (maxsize=1) and Windows capture exclusion.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from queue import Empty, Queue
from typing import Dict, List, Optional, Tuple

import cv2
import mss
import numpy as np

from utils import FPSCounter, RateLimiter

logger = logging.getLogger("vision_hud.capture")

WDA_EXCLUDEFROMCAPTURE = 0x00000011


def list_monitors() -> List[Dict[str, int]]:
    """Return available monitors as dicts: {index, left, top, width, height}."""
    try:
        with mss.mss() as sct:
            result: List[Dict[str, int]] = []
            for i, mon in enumerate(sct.monitors[1:]):
                result.append({
                    "index": i,
                    "left": int(mon["left"]),
                    "top": int(mon["top"]),
                    "width": int(mon["width"]),
                    "height": int(mon["height"]),
                })
            if len(sct.monitors) > 2:
                all_mon = sct.monitors[0]
                result.append({
                    "index": -1,
                    "left": int(all_mon["left"]),
                    "top": int(all_mon["top"]),
                    "width": int(all_mon["width"]),
                    "height": int(all_mon["height"]),
                })
            if result:
                return result
    except Exception as exc:
        logger.warning("Failed to enumerate monitors via MSS: %s", exc)
    return [{"index": 0, "left": 0, "top": 0, "width": 1920, "height": 1080}]


class ScreenCapture:
    """Threaded capture engine supporting Screen, Webcam, and Local Video."""

    def __init__(
        self,
        monitor_index: int = 0,
        target_fps: int = 30,
        region: Optional[Tuple[int, int, int, int]] = None,
        target_resolution: Optional[Tuple[int, int]] = None,
        source_type: str = "screen",
        webcam_index: int = 0,
        video_path: str = "",
    ) -> None:
        self._lock = threading.Lock()
        self._monitor_index = int(monitor_index)
        self._region: Optional[Tuple[int, int, int, int]] = region
        self._target_resolution = target_resolution
        self._source_type = source_type if source_type in ("screen", "webcam", "video") else "screen"
        self._webcam_index = int(webcam_index)
        self._video_path = str(video_path or "")

        self._rate_limiter = RateLimiter(float(target_fps))
        self._fps_counter = FPSCounter(window=30)

        self._frame_queue: Queue[np.ndarray] = Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._overlay_hwnd: Optional[int] = None
        self._exclusion_active = False
        self._last_error: str = ""
        self._error_count = 0
        self._source_changed = False

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop, name="CaptureThread", daemon=True
        )
        self._thread.start()
        logger.info("Capture started (source=%s, monitor=%d)", self._source_type, self._monitor_index)

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except Empty:
                break
        logger.info("Capture stopped.")

    def get_latest_frame(self) -> Optional[np.ndarray]:
        latest: Optional[np.ndarray] = None
        try:
            while True:
                latest = self._frame_queue.get_nowait()
        except Empty:
            pass
        return latest

    def set_source(
        self, source_type: str, webcam_index: int = 0, video_path: str = ""
    ) -> None:
        with self._lock:
            self._source_type = source_type if source_type in ("screen", "webcam", "video") else "screen"
            self._webcam_index = int(webcam_index)
            self._video_path = str(video_path or "")
            self._source_changed = True
        logger.info("Capture source switched to %s", self._source_type)

    def set_monitor(self, index: int) -> None:
        with self._lock:
            self._monitor_index = int(index)

    def set_fps(self, fps: float) -> None:
        self._rate_limiter.set_fps(max(1.0, float(fps)))

    def set_region(self, region: Optional[Tuple[int, int, int, int]]) -> None:
        with self._lock:
            self._region = region

    def set_target_resolution(self, resolution: Optional[Tuple[int, int]]) -> None:
        with self._lock:
            self._target_resolution = resolution

    def set_overlay_hwnd(self, hwnd: int) -> bool:
        self._overlay_hwnd = hwnd
        self._exclusion_active = self._apply_capture_exclusion(hwnd)
        return self._exclusion_active

    def get_actual_fps(self) -> float:
        return self._fps_counter.fps

    def get_status(self) -> Dict[str, object]:
        with self._lock:
            return {
                "running": self._running,
                "source_type": self._source_type,
                "monitor": self._monitor_index,
                "region": self._region,
                "fps": round(self._fps_counter.fps, 1),
                "exclusion_active": self._exclusion_active,
                "last_error": self._last_error,
            }

    @staticmethod
    def _apply_capture_exclusion(hwnd: int) -> bool:
        try:
            user32 = ctypes.windll.user32
            ok = bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
            if ok:
                logger.info("Overlay excluded from capture (WDA_EXCLUDEFROMCAPTURE, hwnd=%d)", hwnd)
            else:
                logger.warning("SetWindowDisplayAffinity failed (hwnd=%d).", hwnd)
            return ok
        except Exception as exc:
            logger.warning("SetWindowDisplayAffinity unavailable: %s", exc)
            return False

    def _push_frame(self, frame: np.ndarray) -> None:
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except Empty:
                pass
        self._frame_queue.put_nowait(frame)
        self._fps_counter.tick()
        self._error_count = 0
        self._last_error = ""

    def _capture_loop(self) -> None:
        cap_cv: Optional[cv2.VideoCapture] = None
        try:
            with mss.mss() as sct:
                while not self._stop_event.is_set():
                    self._rate_limiter.wait()
                    with self._lock:
                        src = self._source_type
                        cam_idx = self._webcam_index
                        vid_path = self._video_path
                        changed = self._source_changed
                        self._source_changed = False

                    if changed and cap_cv is not None:
                        cap_cv.release()
                        cap_cv = None

                    try:
                        if src == "screen":
                            if cap_cv is not None:
                                cap_cv.release()
                                cap_cv = None
                            frame = self._grab_screen(sct)
                        else:
                            if cap_cv is None or not cap_cv.isOpened():
                                target = cam_idx if src == "webcam" else vid_path
                                if src == "video" and not vid_path:
                                    self._last_error = "No video file selected."
                                    time.sleep(0.25)
                                    continue
                                cap_cv = (
                                    cv2.VideoCapture(target, cv2.CAP_DSHOW)
                                    if src == "webcam"
                                    else cv2.VideoCapture(target)
                                )
                                if not cap_cv.isOpened():
                                    self._last_error = f"Cannot open {src} source ({target})."
                                    time.sleep(0.3)
                                    continue
                            ok, frame = cap_cv.read()
                            if not ok or frame is None:
                                if src == "video":
                                    cap_cv.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                    continue
                                self._last_error = "Webcam disconnected or frame read failed."
                                cap_cv.release()
                                cap_cv = None
                                time.sleep(0.2)
                                continue

                        if frame is not None:
                            self._push_frame(frame)
                    except Exception as exc:
                        self._error_count += 1
                        self._last_error = str(exc)
                        logger.warning("Capture error #%d: %s", self._error_count, exc)
                        if self._error_count >= 15:
                            break
                        time.sleep(0.1)
        except Exception as exc:
            self._last_error = str(exc)
            logger.exception("Fatal error in Capture loop: %s", exc)
        finally:
            if cap_cv is not None:
                cap_cv.release()
            self._running = False

    def _grab_screen(self, sct: mss.mss) -> Optional[np.ndarray]:
        with self._lock:
            mon_idx = self._monitor_index
            region = self._region
            target_res = self._target_resolution

        monitors = sct.monitors
        if len(monitors) < 2:
            return None

        if mon_idx == -1:
            mss_idx = 0
        else:
            mss_idx = mon_idx + 1
            if mss_idx < 1 or mss_idx >= len(monitors):
                mss_idx = 1

        mon = monitors[mss_idx]
        if region is not None:
            rx, ry, rw, rh = region
            rw = max(64, min(int(rw), mon["width"]))
            rh = max(64, min(int(rh), mon["height"]))
            rx = max(0, min(int(rx), mon["width"] - rw))
            ry = max(0, min(int(ry), mon["height"] - rh))
            rect = {
                "left": mon["left"] + rx,
                "top": mon["top"] + ry,
                "width": rw,
                "height": rh,
            }
        else:
            rect = mon

        shot = sct.grab(rect)
        bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape((shot.height, shot.width, 4))
        bgr = np.ascontiguousarray(bgra[:, :, :3])

        if target_res is not None:
            tw, th = int(target_res[0]), int(target_res[1])
            if tw > 0 and th > 0 and (bgr.shape[1] != tw or bgr.shape[0] != th):
                bgr = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_LINEAR)

        return bgr
