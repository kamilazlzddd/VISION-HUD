# -*- coding: utf-8 -*-
"""
VISION HUD — Attribute Analysis Engine
=========================================
Asynchronously analyzes upper/lower clothing color (AZ/EN),
face visibility (no identity recognition), relative screen distance,
and movement status on a separate background worker thread.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    _HAS_NUMPY = False

if TYPE_CHECKING:
    import numpy as np  # noqa: F811

from utils import COLOR_NAMES as _COLOR_NAMES
from utils import center_crop_bbox, hsv_to_key

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

logger = logging.getLogger("vision_hud.attributes")

_hsv_to_key = hsv_to_key


@dataclass
class AttributeResult:
    """Cached attribute output for one Track ID."""
    track_id: int
    upper_color_az: str = "Naməlum"
    upper_color_en: str = "Unknown"
    lower_color_az: str = "Naməlum"
    lower_color_en: str = "Unknown"
    face_status: str = "UNCERTAIN"
    distance_label: str = "MEDIUM"
    screen_scale: int = 0
    movement_status: str = "UNKNOWN"
    movement_confidence: float = 0.0
    timestamp: float = 0.0
    is_valid: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "upper_color_az": self.upper_color_az,
            "upper_color_en": self.upper_color_en,
            "lower_color_az": self.lower_color_az,
            "lower_color_en": self.lower_color_en,
            "face_status": self.face_status,
            "distance_label": self.distance_label,
            "screen_scale": self.screen_scale,
            "movement_status": self.movement_status,
            "movement_confidence": self.movement_confidence,
            "timestamp": self.timestamp,
            "is_valid": self.is_valid,
        }


def classify_color(region_bgr: Optional[np.ndarray], language: str = "en") -> str:
    """Classify dominant clothing color of a BGR crop using HSV median/k-means."""
    unknown_str = _COLOR_NAMES.get(language, _COLOR_NAMES["en"])["unknown"]
    if not _HAS_CV2 or region_bgr is None or region_bgr.size == 0:
        return unknown_str
    h, w = region_bgr.shape[:2]
    if h < 6 or w < 6:
        return unknown_str

    hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)

    # Reject extremely dark shadows only if mixed with bright areas; use median HSV
    h_med = int(np.median(pixels[:, 0]))
    s_med = int(np.median(pixels[:, 1]))
    v_med = int(np.median(pixels[:, 2]))

    # Low variance / muddy shadow check
    if v_med < 12 and float(np.std(pixels[:, 2])) < 3.0:
        return _COLOR_NAMES.get(language, _COLOR_NAMES["en"])["black"]

    key = _hsv_to_key(h_med, s_med, v_med)
    return _COLOR_NAMES.get(language, _COLOR_NAMES["en"]).get(key, unknown_str)


_FACE_CASCADE: Any = None
_FACE_LOCK = threading.Lock()


def _get_face_cascade() -> Any:
    global _FACE_CASCADE
    if not _HAS_CV2:
        return None
    with _FACE_LOCK:
        if _FACE_CASCADE is None:
            xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            clf = cv2.CascadeClassifier(xml)
            _FACE_CASCADE = clf if not clf.empty() else None
        return _FACE_CASCADE


@dataclass
class _AttrTask:
    track_id: int
    frame: np.ndarray
    bbox: Tuple[int, int, int, int]
    frame_h: int


class AttributeAnalyzer:
    """Asynchronous attribute analysis worker with 15-frame refresh gating."""

    def __init__(
        self,
        update_interval_frames: int = 15,
        language: str = "en",
    ) -> None:
        self._interval = max(1, int(update_interval_frames))
        self._language = language if language in ("en", "az") else "en"

        self._lock = threading.Lock()
        self._cache: Dict[int, AttributeResult] = {}
        self._counters: Dict[int, int] = {}
        self._queue: Queue[Optional[_AttrTask]] = Queue(maxsize=16)

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop, name="AttributeWorker", daemon=True
        )
        self._thread.start()
        logger.info("AttributeAnalyzer started (interval=%d frames)", self._interval)

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        logger.info("AttributeAnalyzer stopped.")

    def set_language(self, language: str) -> None:
        if language in ("en", "az"):
            self._language = language

    def submit(
        self,
        track_id: int,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        frame_h: int,
    ) -> None:
        """Queue an attribute task every N frames per track."""
        if not self._running or frame is None or frame.size == 0:
            return
        with self._lock:
            cnt = self._counters.get(track_id, self._interval)
            if cnt < self._interval:
                self._counters[track_id] = cnt + 1
                return
            self._counters[track_id] = 0

        # Copy only the person ROI to minimize memory traffic
        fh, fw = frame.shape[:2]
        x1 = max(0, min(int(bbox[0]), fw - 1))
        y1 = max(0, min(int(bbox[1]), fh - 1))
        x2 = max(0, min(int(bbox[2]), fw))
        y2 = max(0, min(int(bbox[3]), fh))
        if x2 <= x1 or y2 <= y1:
            return

        roi = frame[y1:y2, x1:x2].copy()
        task = _AttrTask(
            track_id=track_id,
            frame=roi,
            bbox=(0, 0, x2 - x1, y2 - y1),
            frame_h=frame_h,
        )
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except Empty:
                pass
        try:
            self._queue.put_nowait(task)
        except Exception:
            pass

    def get_result(self, track_id: int) -> Optional[AttributeResult]:
        with self._lock:
            return self._cache.get(track_id)

    def clear_track(self, track_id: int) -> None:
        with self._lock:
            self._cache.pop(track_id, None)
            self._counters.pop(track_id, None)

    def clear_all(self) -> None:
        with self._lock:
            self._cache.clear()
            self._counters.clear()

    @staticmethod
    def _estimate_distance(
        bbox: Tuple[int, int, int, int], frame_h: int
    ) -> Dict[str, Any]:
        """Estimate relative screen-space distance (CLOSE / MEDIUM / FAR)."""
        if frame_h <= 0:
            return {"label": "MEDIUM", "screen_scale": 0}
        h_px = max(0, bbox[3] - bbox[1])
        scale_pct = max(0, min(100, int(round((h_px / frame_h) * 100.0))))
        if h_px > frame_h * 0.50:
            label = "CLOSE"
        elif h_px >= frame_h * 0.20:
            label = "MEDIUM"
        else:
            label = "FAR"
        return {"label": label, "screen_scale": scale_pct}

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.5)
            except Empty:
                continue
            if task is None:
                break
            try:
                res = self._process_task(task)
                with self._lock:
                    self._cache[task.track_id] = res
            except Exception as exc:
                logger.warning("Attribute task error (track %d): %s", task.track_id, exc)
        self._running = False

    def _process_task(self, task: _AttrTask) -> AttributeResult:
        roi = task.frame
        rh, rw = roi.shape[:2]

        # Upper body: 20%-55%, Lower body: 55%-90% with central crop
        ux1, uy1, ux2, uy2 = center_crop_bbox(0, int(rh * 0.20), rw, int(rh * 0.55), 0.18)
        lx1, ly1, lx2, ly2 = center_crop_bbox(0, int(rh * 0.55), rw, int(rh * 0.90), 0.18)

        upper_crop = roi[uy1:uy2, ux1:ux2] if uy2 > uy1 and ux2 > ux1 else None
        lower_crop = roi[ly1:ly2, lx1:lx2] if ly2 > ly1 and lx2 > lx1 else None

        upper_az = classify_color(upper_crop, "az")
        upper_en = classify_color(upper_crop, "en")
        lower_az = classify_color(lower_crop, "az")
        lower_en = classify_color(lower_crop, "en")

        # Face visibility only (no recognition / no saving)
        face_status = self._detect_face_visibility(roi[0:max(1, int(rh * 0.28)), :])

        dist = self._estimate_distance((0, 0, rw, rh), task.frame_h)

        return AttributeResult(
            track_id=task.track_id,
            upper_color_az=upper_az,
            upper_color_en=upper_en,
            lower_color_az=lower_az,
            lower_color_en=lower_en,
            face_status=face_status,
            distance_label=dist["label"],
            screen_scale=dist["screen_scale"],
            timestamp=time.time(),
            is_valid=True,
        )

    @staticmethod
    def _detect_face_visibility(head_roi: np.ndarray) -> str:
        cascade = _get_face_cascade()
        if not _HAS_CV2 or cascade is None or head_roi.size == 0:
            return "UNCERTAIN"
        h, w = head_roi.shape[:2]
        if h < 20 or w < 20:
            return "UNCERTAIN"
        gray = cv2.cvtColor(head_roi, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(18, 18))
        if len(faces) > 0:
            return "VISIBLE"
        return "NOT VISIBLE" if (w >= 40 and h >= 40) else "UNCERTAIN"
