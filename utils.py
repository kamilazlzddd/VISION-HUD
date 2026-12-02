# -*- coding: utf-8 -*-
"""
VISION HUD — Shared Utilities
===============================
Logging setup, bounding-box math, HSV colour naming, FPS/latency helpers,
and anonymous session CSV export.
"""

from __future__ import annotations

import csv
import logging
import logging.handlers
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Paths & Logging
# ---------------------------------------------------------------------------
def get_app_dir() -> Path:
    """Return the root directory of the VISION-HUD application."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent.resolve()
    return Path(__file__).parent.resolve()


def setup_logging(logs_dir: Optional[Union[str, Path]] = None, level: int = logging.INFO) -> logging.Logger:
    """Configure UTF-8 rotating file logging and console output."""
    target_dir = Path(logs_dir) if logs_dir else (get_app_dir() / "logs")
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "vision_hud.log"

    root = logging.getLogger("vision_hud")
    if root.handlers:
        return root

    root.setLevel(logging.DEBUG)
    fmt_file = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fmt_console = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")

    try:
        fh = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt_file)
        root.addHandler(fh)
    except OSError as exc:
        print(f"[WARNING] Cannot create log file {log_file}: {exc}", file=sys.stderr)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt_console)
    root.addHandler(ch)
    return root


# ---------------------------------------------------------------------------
# Numeric & Bounding-Box Helpers
# ---------------------------------------------------------------------------
def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp numeric value into [lo, hi]."""
    return max(lo, min(hi, value))


def smooth_value(current: float, target: float, alpha: float) -> float:
    """Exponential moving average step."""
    a = clamp(alpha, 0.0, 1.0)
    return current + (target - current) * a


def bbox_area(x1: float, y1: float, x2: float, y2: float) -> float:
    """Return pixel area of [x1, y1, x2, y2], or 0 for inverted/degenerate boxes."""
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


def clamp_box(
    x1: int, y1: int, x2: int, y2: int, frame_w: int, frame_h: int
) -> Tuple[int, int, int, int]:
    """Clamp integer bounding box coordinates within [0, frame_w) x [0, frame_h)."""
    return (
        max(0, min(int(x1), frame_w - 1)),
        max(0, min(int(y1), frame_h - 1)),
        max(0, min(int(x2), frame_w - 1)),
        max(0, min(int(y2), frame_h - 1)),
    )


def bbox_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = bbox_area(ax1, ay1, ax2, ay2)
    area_b = bbox_area(bx1, by1, bx2, by2)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def scale_bbox(
    bbox: Tuple[int, int, int, int], scale_x: float, scale_y: float
) -> Tuple[int, int, int, int]:
    """Scale (x1, y1, x2, y2) by (scale_x, scale_y)."""
    x1, y1, x2, y2 = bbox
    return (
        int(round(x1 * scale_x)),
        int(round(y1 * scale_y)),
        int(round(x2 * scale_x)),
        int(round(y2 * scale_y)),
    )


def center_crop_bbox(
    x1: int, y1: int, x2: int, y2: int, margin_ratio: float = 0.1
) -> Tuple[int, int, int, int]:
    """Shrink bounding box inward by margin_ratio on each edge."""
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    dx = int(round(w * margin_ratio))
    dy = int(round(h * margin_ratio))
    nx1 = x1 + dx
    ny1 = y1 + dy
    nx2 = x2 - dx
    ny2 = y2 - dy
    if nx2 <= nx1 or ny2 <= ny1:
        return (x1, y1, x2, y2)
    return (nx1, ny1, nx2, ny2)


def is_valid_bbox(x1: float, y1: float, x2: float, y2: float, min_size: int = 10) -> bool:
    """Return True if bounding box has positive dimensions >= min_size."""
    return (x2 - x1) >= min_size and (y2 - y1) >= min_size


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def format_fps(fps: float) -> str:
    return f"{fps:.1f} FPS"


def format_ms(ms: float) -> str:
    return f"{ms:.1f} ms"


# ---------------------------------------------------------------------------
# Colour Classification Helper (shared with attributes.py & tests)
# ---------------------------------------------------------------------------
COLOR_NAMES: Dict[str, Dict[str, str]] = {
    "az": {
        "black": "Qara",
        "white": "Ağ",
        "gray": "Boz",
        "light_gray": "Açıq Boz",
        "dark_gray": "Tünd Boz",
        "red": "Qırmızı",
        "dark_red": "Tünd Qırmızı",
        "blue": "Mavi",
        "dark_blue": "Tünd Göy",
        "light_blue": "Açıq Mavi",
        "green": "Yaşıl",
        "dark_green": "Tünd Yaşıl",
        "yellow": "Sarı",
        "orange": "Narıncı",
        "purple": "Bənövşəyi",
        "pink": "Çəhrayı",
        "beige": "Bej",
        "brown": "Qəhvəyi",
        "unknown": "Naməlum",
    },
    "en": {
        "black": "Black",
        "white": "White",
        "gray": "Gray",
        "light_gray": "Light Gray",
        "dark_gray": "Dark Gray",
        "red": "Red",
        "dark_red": "Dark Red",
        "blue": "Blue",
        "dark_blue": "Dark Blue",
        "light_blue": "Light Blue",
        "green": "Green",
        "dark_green": "Dark Green",
        "yellow": "Yellow",
        "orange": "Orange",
        "purple": "Purple",
        "pink": "Pink",
        "beige": "Beige",
        "brown": "Brown",
        "unknown": "Unknown",
    },
}


def hsv_to_key(h: int, s: int, v: int) -> str:
    """Map an OpenCV HSV triplet (H:0-179, S:0-255, V:0-255) to a canonical color key."""
    # Achromatic checks first
    if v < 50:
        return "black"
    if s < 35:
        if v > 200:
            return "white"
        if v >= 140:
            return "light_gray"
        if v >= 90:
            return "gray"
        return "dark_gray"

    # Low saturation warm tones -> beige
    if 12 <= h <= 28 and s < 85 and v >= 150:
        return "beige"

    # Chromatic hues (OpenCV H in 0..179)
    if h < 10 or h >= 170:
        if s < 130 and v > 170:
            return "pink"
        return "dark_red" if v < 105 else "red"
    if 10 <= h < 22:
        if v < 120:
            return "brown"
        return "orange"
    if 22 <= h < 36:
        return "yellow"
    if 36 <= h < 82:
        return "dark_green" if v < 105 else "green"
    if 82 <= h < 102:
        return "light_blue"
    if 102 <= h < 130:
        return "dark_blue" if v < 105 else "blue"
    if 130 <= h < 152:
        return "purple"
    if 152 <= h < 170:
        return "pink"
    return "unknown"


def hsv_to_color_name(hsv: Sequence[int], language: str = "en") -> str:
    """Convert an OpenCV [H, S, V] sequence into a localized color name."""
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    key = hsv_to_key(h, s, v)
    table = COLOR_NAMES.get(language, COLOR_NAMES["en"])
    return table.get(key, table["unknown"])


# ---------------------------------------------------------------------------
# Anonymous Session CSV Export (Privacy-compliant)
# ---------------------------------------------------------------------------
def export_session_stats(stats: Dict[str, Any], filepath: str) -> bool:
    """Export anonymized aggregate session statistics to a CSV file.
    Never writes images, face data, or personal identifiers.
    """
    try:
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["metric", "value", "exported_utc"])
            for k, v in stats.items():
                writer.writerow([str(k), str(v), timestamp_utc])
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Timing Helpers
# ---------------------------------------------------------------------------
class FPSCounter:
    """Rolling-window FPS calculator."""

    def __init__(self, window: int = 30) -> None:
        self._times: list = []
        self._window = max(2, window)

    def tick(self) -> None:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


class RateLimiter:
    """Thread sleep pacer to cap loop rate."""

    def __init__(self, fps: float) -> None:
        self._min_interval = 1.0 / max(fps, 0.1)
        self._last = 0.0

    def set_fps(self, fps: float) -> None:
        self._min_interval = 1.0 / max(fps, 0.1)

    def wait(self) -> None:
        now = time.perf_counter()
        elapsed = now - self._last
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last = time.perf_counter()
