"""
main.py — VISION HUD Application Entry Point & Main Control Panel.
===================================================================
Professional Windows 10/11 Desktop Interface for Real-Time Computer
Vision Analytics with Transparent Tactical HUD Overlay.

Author: Senior Computer Vision Engineer & Desktop GUI Architect
Version: 1.0.0
"""

from __future__ import annotations

import collections
import csv
import dataclasses
import logging
import os
import pathlib
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Qt imports
# ---------------------------------------------------------------------------
try:
    from PyQt5.QtCore import (
        QAbstractNativeEventFilter,
        QPoint,
        QRect,
        QSize,
        Qt,
        QThread,
        QTimer,
        pyqtSignal,
        pyqtSlot,
    )
    from PyQt5.QtGui import (
        QBrush,
        QColor,
        QFont,
        QIcon,
        QKeySequence,
        QLinearGradient,
        QPainter,
        QPalette,
        QPen,
        QPixmap,
    )
    from PyQt5.QtWidgets import (
        QAction,
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMenu,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QRadioButton,
        QScrollArea,
        QShortcut,
        QSizePolicy,
        QSlider,
        QSpinBox,
        QSplitter,
        QStackedWidget,
        QSystemTrayIcon,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
    _HAS_PYQT5 = True
except ImportError:
    _HAS_PYQT5 = False

# ---------------------------------------------------------------------------
# Internal project modules
# ---------------------------------------------------------------------------
from attributes import AttributeAnalyzer, AttributeResult
from capture import ScreenCapture, list_monitors
from config import (
    APP_NAME,
    APP_VERSION,
    DEFAULT_CAPTURE_FPS,
    DEFAULT_CONFIDENCE,
    DEFAULT_DETECTION_FPS,
    DEFAULT_IOU,
    DEFAULT_MODEL,
    DEFAULT_MONITOR,
    DEFAULT_OBJECT_MODEL,
    HUD_THEMES,
    PERFORMANCE_PROFILES,
    PROTECTED_PROCESSES,
    SUPPORTED_MODELS,
    ConfigManager,
)
from detector import Detection, HumanDetector, ObjectDetection
from offline_inspector import OfflineInspector
from overlay_ui import HUDConfig, HUDOverlay, create_overlay
from system_monitor import SystemMonitor, SystemStats
from tracker import (
    TrackInfo,
    TrackManager,
    analyze_gesture,
    analyze_head_gaze,
    analyze_posture,
)
import utils
from window_guard import GuardStatus, WindowGuard

logger = logging.getLogger("vision_hud.main")

# ---------------------------------------------------------------------------
# Application Stylesheet (Windows 11 Dark Mica / Graphite theme)
# ---------------------------------------------------------------------------
APP_STYLESHEET = """
QMainWindow, QWidget#central_widget {
    background-color: #12141c;
    color: #e2e8f0;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    font-size: 13px;
}

QTabWidget::pane {
    border: 1px solid #1e2433;
    background: #171b26;
    border-radius: 8px;
    margin-top: -1px;
}

QTabBar::tab {
    background: #12141c;
    color: #94a3b8;
    padding: 10px 22px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid #1e2433;
    border-bottom: none;
    font-weight: 600;
}

QTabBar::tab:selected {
    background: #171b26;
    color: #00d4ff;
    border-top: 2px solid #00d4ff;
}

QTabBar::tab:hover:!selected {
    background: #1b2030;
    color: #cbd5e1;
}

QGroupBox {
    border: 1px solid #232b3e;
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 16px;
    padding-left: 10px;
    padding-right: 10px;
    padding-bottom: 10px;
    font-weight: 600;
    color: #00d4ff;
    background-color: #151924;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 6px;
    background-color: #151924;
}

QPushButton {
    background-color: #1e2638;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 8px 16px;
    min-height: 28px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2a354d;
    border-color: #00d4ff;
    color: #ffffff;
}

QPushButton:pressed {
    background-color: #161e2e;
}

QPushButton:disabled {
    background-color: #151923;
    color: #475569;
    border-color: #1e2433;
}

QPushButton#start_btn {
    background-color: #064e3b;
    border: 1px solid #10b981;
    color: #a7f3d0;
}
QPushButton#start_btn:hover {
    background-color: #047857;
    color: #ffffff;
}

QPushButton#pause_btn {
    background-color: #78350f;
    border: 1px solid #f59e0b;
    color: #fde68a;
}
QPushButton#pause_btn:hover {
    background-color: #b45309;
    color: #ffffff;
}

QPushButton#stop_btn {
    background-color: #7f1d1d;
    border: 1px solid #ef4444;
    color: #fecaca;
}
QPushButton#stop_btn:hover {
    background-color: #b91c1c;
    color: #ffffff;
}

QPushButton#cyan_btn {
    background-color: #0e3b54;
    border: 1px solid #00d4ff;
    color: #00d4ff;
}
QPushButton#cyan_btn:hover {
    background-color: #145374;
    color: #ffffff;
}

QSlider::groove:horizontal {
    background: #1e2433;
    height: 6px;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #00d4ff;
    width: 16px;
    height: 16px;
    border-radius: 8px;
    margin: -5px 0;
}

QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}

QComboBox {
    background: #19202e;
    border: 1px solid #2d3748;
    border-radius: 6px;
    padding: 6px 12px;
    color: #e2e8f0;
}
QComboBox:hover {
    border-color: #00d4ff;
}
QComboBox QAbstractItemView {
    background: #19202e;
    border: 1px solid #00d4ff;
    color: #e2e8f0;
    selection-background-color: #0284c7;
    selection-color: #ffffff;
}

QTableWidget {
    background-color: #141722;
    border: 1px solid #1e2433;
    gridline-color: #1e2433;
    color: #e2e8f0;
    border-radius: 6px;
}
QTableWidget::item {
    padding: 6px 10px;
}
QTableWidget::item:selected {
    background-color: #0f3460;
    color: #00d4ff;
}
QHeaderView::section {
    background-color: #19202e;
    color: #94a3b8;
    border: none;
    border-bottom: 1px solid #2d3748;
    padding: 8px 10px;
    font-weight: 600;
}

QListWidget {
    background-color: #141722;
    border: 1px solid #1e2433;
    border-radius: 6px;
    color: #e2e8f0;
}
QListWidget::item {
    padding: 6px 10px;
}
QListWidget::item:selected {
    background-color: #0f3460;
    color: #00d4ff;
}

QLineEdit {
    background: #19202e;
    border: 1px solid #2d3748;
    border-radius: 6px;
    padding: 6px 10px;
    color: #f1f5f9;
}
QLineEdit:focus {
    border-color: #00d4ff;
}

QProgressBar {
    background: #1e2433;
    border-radius: 4px;
    text-align: center;
    color: #f1f5f9;
    font-size: 11px;
    font-weight: bold;
    height: 14px;
}
QProgressBar::chunk {
    background: #00d4ff;
    border-radius: 4px;
}

QCheckBox {
    color: #cbd5e1;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #334155;
    border-radius: 4px;
    background: #19202e;
}
QCheckBox::indicator:checked {
    background: #00d4ff;
    border-color: #00d4ff;
}

QScrollBar:vertical {
    background: #12141c;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #2d3748;
    min-height: 20px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #4a5568;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""

# ---------------------------------------------------------------------------
# Vector Icon Helper (No Emoji in Control Panel)
# ---------------------------------------------------------------------------
def _make_vector_icon(kind: str, color_hex: str = "#00d4ff", size: int = 16) -> "QIcon":
    """Render a crisp geometric vector QIcon using QPainter (zero emoji dependency)."""
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    col = QColor(color_hex)
    pen = QPen(col, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)

    if kind == "play":
        p.setBrush(QBrush(col))
        p.drawPolygon(QPoint(4, 3), QPoint(13, 8), QPoint(4, 13))
    elif kind == "pause":
        p.setBrush(QBrush(col))
        p.drawRect(3, 3, 3, 10)
        p.drawRect(10, 3, 3, 10)
    elif kind == "resume":
        p.setBrush(QBrush(col))
        p.drawPolygon(QPoint(2, 3), QPoint(8, 8), QPoint(2, 13))
        p.drawPolygon(QPoint(8, 3), QPoint(14, 8), QPoint(8, 13))
    elif kind == "stop":
        p.setBrush(QBrush(col))
        p.drawRect(3, 3, 10, 10)
    elif kind == "eye":
        p.drawEllipse(2, 4, 12, 8)
        p.setBrush(QBrush(col))
        p.drawEllipse(6, 6, 4, 4)
    elif kind == "gear":
        p.drawEllipse(4, 4, 8, 8)
        p.drawLine(8, 1, 8, 3)
        p.drawLine(8, 13, 8, 15)
        p.drawLine(1, 8, 3, 8)
        p.drawLine(13, 8, 15, 8)
    elif kind == "export":
        p.drawLine(8, 2, 8, 10)
        p.drawLine(5, 7, 8, 10)
        p.drawLine(11, 7, 8, 10)
        p.drawLine(3, 13, 13, 13)
    elif kind == "clear":
        p.drawLine(4, 4, 12, 12)
        p.drawLine(12, 4, 4, 12)
    elif kind == "save":
        p.drawRect(3, 3, 10, 10)
        p.drawRect(5, 3, 6, 4)
    elif kind == "reset":
        p.drawArc(3, 3, 10, 10, 45 * 16, 270 * 16)
        p.drawLine(11, 3, 13, 6)
    elif kind == "plus":
        p.drawLine(8, 3, 8, 13)
        p.drawLine(3, 8, 13, 8)
    elif kind == "minus":
        p.drawLine(3, 8, 13, 8)
    elif kind == "shield":
        p.drawPolygon(QPoint(8, 2), QPoint(14, 5), QPoint(12, 12), QPoint(8, 15), QPoint(4, 12), QPoint(2, 5))

    p.end()
    return QIcon(pix)


# ---------------------------------------------------------------------------
# Windows Global Hotkey Filter (Works even when dashboard is hidden)
# ---------------------------------------------------------------------------
class GlobalHotkeyManager(QAbstractNativeEventFilter):
    """Registers system-wide Windows hotkeys via user32.RegisterHotKey."""

    WM_HOTKEY = 0x0312
    MOD_CONTROL = 0x0002
    MOD_SHIFT = 0x0004
    MOD_NOREPEAT = 0x4000

    VK_F8 = 0x77
    VK_F9 = 0x78
    VK_F10 = 0x79
    VK_F11 = 0x7A
    VK_H = 0x48
    VK_P = 0x50

    def __init__(self, callbacks: Dict[int, Any]) -> None:
        super().__init__()
        self._callbacks = callbacks
        self._registered_ids: List[int] = []
        self.conflicts: List[str] = []

    def register_all(self) -> List[str]:
        """Attempt to register all global hotkeys. Returns list of conflicting labels."""
        self.conflicts.clear()
        if sys.platform != "win32":
            return self.conflicts
        try:
            import ctypes
            user32 = ctypes.windll.user32
            specs = [
                (1, self.MOD_NOREPEAT, self.VK_F8, "F8 (Toggle HUD)"),
                (2, self.MOD_NOREPEAT, self.VK_F9, "F9 (Safe Exit)"),
                (3, self.MOD_NOREPEAT, self.VK_F10, "F10 (Pause/Resume)"),
                (4, self.MOD_NOREPEAT, self.VK_F11, "F11 (Cycle HUD Theme)"),
                (5, self.MOD_CONTROL | self.MOD_SHIFT | self.MOD_NOREPEAT, self.VK_H, "Ctrl+Shift+H (Show Window)"),
                (6, self.MOD_CONTROL | self.MOD_SHIFT | self.MOD_NOREPEAT, self.VK_P, "Ctrl+Shift+P (Emergency Pause)"),
            ]
            for hk_id, mods, vk, label in specs:
                if user32.RegisterHotKey(None, hk_id, mods, vk):
                    self._registered_ids.append(hk_id)
                else:
                    self.conflicts.append(label)
                    logger.warning("Global hotkey conflict for %s", label)
        except Exception as exc:
            logger.warning("Global hotkey registration failed: %s", exc)
        return self.conflicts

    def unregister_all(self) -> None:
        if sys.platform != "win32":
            return
        try:
            import ctypes
            user32 = ctypes.windll.user32
            for hk_id in self._registered_ids:
                user32.UnregisterHotKey(None, hk_id)
            self._registered_ids.clear()
        except Exception:
            pass

    def nativeEventFilter(self, eventType, message):  # noqa: N802
        if sys.platform == "win32":
            try:
                import ctypes
                import ctypes.wintypes
                msg = ctypes.wintypes.MSG.from_address(int(message))
                if msg.message == self.WM_HOTKEY:
                    hk_id = int(msg.wParam)
                    cb = self._callbacks.get(hk_id)
                    if cb is not None:
                        cb()
                        return True, 0
            except Exception:
                pass
        return False, 0


# ---------------------------------------------------------------------------
# Shared HUDConfig Builder (Single source of truth)
# ---------------------------------------------------------------------------
def build_hud_config(cfg: ConfigManager) -> "HUDConfig":
    """Construct a HUDConfig from ConfigManager settings."""
    theme_name = str(cfg.get("theme", "Crimson Red"))
    theme_colors = HUD_THEMES.get(theme_name, HUD_THEMES["Crimson Red"])
    z_rect = cfg.get("zone_rect", [200, 180, 620, 560])
    z_tuple = tuple(z_rect) if (isinstance(z_rect, (list, tuple)) and len(z_rect) == 4) else (200, 180, 620, 560)
    return HUDConfig(
        scale=float(cfg.get("hud_scale", 1.0)),
        box_thickness=int(cfg.get("box_thickness", 2)),
        panel_opacity=float(cfg.get("hud_opacity", 0.88)),
        panel_width=int(cfg.get("panel_width", 235)),
        font_size=int(cfg.get("font_size", 11)),
        corner_length=int(cfg.get("corner_length", 20)),
        animation_speed=float(cfg.get("animation_speed", 1.0)),
        box_color=theme_colors.get("box_color", (255, 45, 65, 235)),
        text_color=theme_colors.get("text_color", (255, 240, 242, 235)),
        panel_color=theme_colors.get("panel_color", (20, 8, 12, 200)),
        accent_color=theme_colors.get("accent_color", (255, 90, 60, 230)),
        skeleton_color=theme_colors.get("skeleton_color", (255, 60, 80, 215)),
        show_labels=bool(cfg.get("show_labels", True)),
        show_info_panel=bool(cfg.get("show_panel", True)),
        show_confidence=bool(cfg.get("show_confidence", True)),
        show_trails=bool(cfg.get("show_trails", True)),
        show_skeleton=bool(cfg.get("show_skeleton", True)),
        show_reticle=bool(cfg.get("show_reticle", True)),
        show_velocity_vector=bool(cfg.get("show_velocity_vector", True)),
        show_proximity_lines=bool(cfg.get("show_proximity_lines", True)),
        show_dwell_time=bool(cfg.get("show_dwell_time", True)),
        zone_enabled=bool(cfg.get("zone_enabled", False)),
        zone_rect=z_tuple,
        language=str(cfg.get("language", "en")),
    )


# ---------------------------------------------------------------------------
# Background Analysis Pipeline Thread
# ---------------------------------------------------------------------------
class AnalysisEngine(QThread):
    """Orchestrates multi-source capture, YOLO pose + object detection,
    ByteTrack tracking, attribute & cursor inspection, system metrics,
    and mandatory safety WindowGuard.
    """

    detections_ready = pyqtSignal(list, dict)
    tactical_ready = pyqtSignal(dict)
    stats_ready = pyqtSignal(dict)
    guard_status_changed = pyqtSignal(str, dict)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        capture: ScreenCapture,
        detector: HumanDetector,
        tracker: TrackManager,
        attributes: AttributeAnalyzer,
        sysmon: SystemMonitor,
        guard: WindowGuard,
        inspector: Optional[OfflineInspector] = None,
        config_manager: Optional[ConfigManager] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.capture = capture
        self.detector = detector
        self.tracker = tracker
        self.attributes = attributes
        self.sysmon = sysmon
        self.guard = guard
        self.inspector = inspector
        self.config_manager = config_manager

        self._running: bool = False
        self._paused: bool = False
        self._lock = threading.Lock()
        self._last_stats_emit: float = 0.0
        self._high_load_streak: int = 0
        self._adaptive_fps_cap: Optional[int] = None
        self._last_event_times: Dict[str, float] = {}

        self.guard.register_callback(self._on_guard_event)

    def _on_guard_event(self, status: str, info: dict) -> None:
        self.guard_status_changed.emit(status, info)

    def start_engine(self) -> bool:
        try:
            self.guard.start()
            self.sysmon.start()
            model_ok = self.detector.start()
            if not model_ok:
                err = self.detector.get_model_info().get("last_error", "Model failed to load.")
                self.error_occurred.emit(
                    f"Detection model could not be loaded: {err}\n"
                    "Check your model path or internet connection."
                )
                return False
            self.capture.start()
            self.attributes.start()
            if self.inspector:
                self.inspector.start()

            self._running = True
            self._paused = False
            self._adaptive_fps_cap = None
            self.start()
            logger.info("AnalysisEngine started.")
            return True
        except Exception as exc:
            logger.error("Failed to start AnalysisEngine: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
            return False

    def pause_engine(self) -> None:
        with self._lock:
            self._paused = True

    def resume_engine(self) -> None:
        with self._lock:
            self._paused = False

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def is_active(self) -> bool:
        with self._lock:
            return self._running

    def stop_engine(self) -> None:
        with self._lock:
            self._running = False
            self._paused = False

        self.wait(1500)
        self.detector.stop()
        self.attributes.stop()
        if self.inspector:
            self.inspector.stop()
        self.capture.stop()
        self.sysmon.stop()
        self.guard.stop()
        logger.info("AnalysisEngine stopped cleanly.")

    def _emit_alert_beep(self) -> None:
        if not self.config_manager or not self.config_manager.get("audio_alerts", False):
            return
        if sys.platform == "win32":
            try:
                import winsound
                threading.Thread(
                    target=lambda: winsound.Beep(980, 75), daemon=True
                ).start()
            except Exception:
                pass

    def _record_event(self, events: List[str], key: str, msg: str, cooldown: float = 4.0) -> None:
        now = time.perf_counter()
        if now - self._last_event_times.get(key, 0.0) >= cooldown:
            self._last_event_times[key] = now
            events.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self._emit_alert_beep()

    def run(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    break
                paused = self._paused

            target_fps = self._adaptive_fps_cap or max(
                1, int(self.detector.get_model_info().get("detection_fps", 15))
            )
            frame_interval = 1.0 / max(1, target_fps)
            now = time.perf_counter()

            if not self.guard.is_safe():
                time.sleep(0.1)
                continue
            if paused:
                time.sleep(0.05)
                continue

            frame = self.capture.get_latest_frame()
            if frame is None or frame.size == 0:
                time.sleep(0.01)
                continue

            t_start = time.perf_counter()
            detections: List[Detection] = self.detector.detect(frame)
            objects: List[ObjectDetection] = self.detector.get_last_objects()
            t_infer = (time.perf_counter() - t_start) * 1000.0
            self.sysmon.record_detection_latency(t_infer)

            active_tracks: List[TrackInfo] = self.tracker.update(detections)
            self.tracker.associate_objects(objects)

            frame_h, frame_w = frame.shape[:2]
            cap_status = self.capture.get_status()
            mon_idx = int(cap_status.get("monitor", 0))
            mons = list_monitors()
            mon_info = next((m for m in mons if m["index"] == mon_idx), mons[0])
            mon_left = int(mon_info.get("left", 0))
            mon_top = int(mon_info.get("top", 0))
            mon_w = max(1, int(mon_info["width"]))
            mon_h = max(1, int(mon_info["height"]))
            roi = cap_status.get("region")
            if roi is not None and cap_status.get("source_type") == "screen":
                rx, ry, rw, rh = roi
                sx = rw / max(1, frame_w)
                sy = rh / max(1, frame_h)
                ox, oy = float(rx), float(ry)
            else:
                sx = mon_w / max(1, frame_w)
                sy = mon_h / max(1, frame_h)
                ox, oy = 0.0, 0.0

            cfg = self.config_manager
            lang = cfg.get("language", "en") if cfg else "en"
            zone_enabled = bool(cfg.get("zone_enabled", False)) if cfg else False
            z_rect = cfg.get("zone_rect", [200, 180, 620, 560]) if cfg else [200, 180, 620, 560]
            prox_thresh = float(cfg.get("proximity_threshold_px", 220)) if cfg else 220.0

            detection_dicts: List[dict] = []
            attr_dicts: Dict[int, dict] = {}
            events: List[str] = []
            zone_breached = False

            for det in detections:
                t_id = det.track_id if det.track_id is not None else 0
                track_obj = self.tracker.get_track(t_id)
                disp_id = track_obj.display_id if track_obj else f"PERSON #{t_id:03d}"

                move_info = self.tracker.analyze_movement(t_id)
                dist_info = self.tracker.estimate_distance((det.x1, det.y1, det.x2, det.y2), frame_h)
                held_item = track_obj.held_item if track_obj else ""
                posture = analyze_posture(det.keypoints, (det.x1, det.y1, det.x2, det.y2))
                action = analyze_gesture(det.keypoints, held_item)
                head_gaze = analyze_head_gaze(det.keypoints)

                dwell_s = int(track_obj.dwell_seconds) if track_obj else 0
                dwell_str = f"{dwell_s // 60:02d}:{dwell_s % 60:02d}"

                if t_id > 0:
                    self.attributes.submit(t_id, frame, (det.x1, det.y1, det.x2, det.y2), frame_h)

                attr_res = self.attributes.get_result(t_id) if t_id > 0 else None
                if attr_res:
                    upper_col = attr_res.upper_color_az if lang == "az" else attr_res.upper_color_en
                    lower_col = attr_res.lower_color_az if lang == "az" else attr_res.lower_color_en
                    face_stat = attr_res.face_status
                else:
                    upper_col = "Analyzing..."
                    lower_col = "Analyzing..."
                    face_stat = "UNCERTAIN"

                sx1 = int(round(det.x1 * sx + ox))
                sy1 = int(round(det.y1 * sy + oy))
                sx2 = int(round(det.x2 * sx + ox))
                sy2 = int(round(det.y2 * sy + oy))
                scaled_trail = (
                    [(int(round(px * sx + ox)), int(round(py * sy + oy))) for px, py, _ in track_obj.trail]
                    if track_obj else []
                )
                scaled_kps = (
                    [(kx * sx + ox, ky * sy + oy, kc) for kx, ky, kc in det.keypoints]
                    if det.keypoints else None
                )

                if posture == "FALLEN":
                    self._record_event(events, f"fall_{t_id}", f"FALL ALERT: {disp_id}")
                if action in ("HANDS UP", "CALLING", "DRINKING"):
                    self._record_event(events, f"act_{t_id}_{action}", f"{disp_id} -> {action}")

                if zone_enabled and len(z_rect) == 4:
                    cx, cy = (sx1 + sx2) // 2, (sy1 + sy2) // 2
                    if z_rect[0] <= cx <= z_rect[2] and z_rect[1] <= cy <= z_rect[3]:
                        zone_breached = True
                        self._record_event(events, f"zone_{t_id}", f"ZONE BREACH: {disp_id}")

                detection_dicts.append({
                    "track_id": t_id,
                    "display_id": disp_id,
                    "x1": sx1, "y1": sy1, "x2": sx2, "y2": sy2,
                    "confidence": det.confidence,
                    "timestamp": det.timestamp,
                    "trail": scaled_trail,
                    "keypoints": scaled_kps,
                })

                attr_dicts[t_id] = {
                    "display_id": disp_id,
                    "upper_color": upper_col,
                    "lower_color": lower_col,
                    "face_status": face_stat,
                    "movement": move_info.get("status", "UNKNOWN"),
                    "vx": move_info.get("vx", 0.0),
                    "vy": move_info.get("vy", 0.0),
                    "posture": posture,
                    "action": action,
                    "head_gaze": head_gaze,
                    "held_item": held_item,
                    "dwell_str": dwell_str,
                    "distance": dist_info.get("label", "MEDIUM"),
                    "screen_scale": dist_info.get("screen_scale", 0),
                    "confidence": det.confidence,
                    "track_status": "ACTIVE",
                }

            scaled_objects = [
                {
                    "label": o.label,
                    "confidence": o.confidence,
                    "x1": int(round(o.x1 * sx + ox)),
                    "y1": int(round(o.y1 * sy + oy)),
                    "x2": int(round(o.x2 * sx + ox)),
                    "y2": int(round(o.y2 * sy + oy)),
                }
                for o in objects
            ]

            prox_pairs = self.tracker.compute_proximity_pairs(active_tracks, prox_thresh)
            if prox_pairs:
                self._record_event(
                    events, "prox", f"CROWD PROXIMITY: {len(prox_pairs)} close pair(s)", cooldown=6.0
                )

            # Cursor AI Inspector (screen mode)
            cursor_payload: Optional[dict] = None
            if (
                self.inspector
                and cfg
                and cfg.get("cursor_inspect_enabled", True)
                and cap_status.get("source_type") == "screen"
                and sys.platform == "win32"
            ):
                try:
                    import ctypes
                    import ctypes.wintypes
                    pt = ctypes.wintypes.POINT()
                    if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                        # Map global cursor -> selected monitor local coords -> frame pixels
                        loc_x = int(pt.x) - mon_left
                        loc_y = int(pt.y) - mon_top
                        if 0 <= loc_x < mon_w and 0 <= loc_y < mon_h:
                            rel_fx = int((loc_x - ox) / max(0.01, sx))
                            rel_fy = int((loc_y - oy) / max(0.01, sy))
                            yolo_hint = ""
                            for o in scaled_objects:
                                if o["x1"] <= loc_x <= o["x2"] and o["y1"] <= loc_y <= o["y2"]:
                                    yolo_hint = o["label"]
                                    break
                            self.inspector.submit_cursor_crop(
                                frame, rel_fx, rel_fy, loc_x, loc_y, yolo_hint=yolo_hint
                            )
                            res = self.inspector.get_latest()
                            if res:
                                cursor_payload = {
                                    "label": res.label,
                                    "confidence": res.confidence,
                                    "detail": res.detail,
                                    "cursor_x": loc_x,
                                    "cursor_y": loc_y,
                                    "source_engine": res.source_engine,
                                }
                except Exception:
                    pass

            self.detections_ready.emit(detection_dicts, attr_dicts)
            self.tactical_ready.emit({
                "detections": detection_dicts,
                "attrs": attr_dicts,
                "objects": scaled_objects,
                "proximity_pairs": prox_pairs,
                "zone_breached": zone_breached,
                "cursor_info": cursor_payload,
                "events": events,
            })

            now_stats = time.time()
            if now_stats - self._last_stats_emit >= 0.8:
                self._last_stats_emit = now_stats
                det_fps_actual = self.detector.get_avg_fps()
                self.sysmon.record_fps(det_fps_actual)
                self._evaluate_adaptive_performance(t_infer)

                session_stats = self.tracker.get_session_stats()
                self.stats_ready.emit({
                    "capture_fps": self.capture.get_actual_fps(),
                    "detection_fps": det_fps_actual,
                    "active_tracks_count": len(active_tracks),
                    "total_detected_session": session_stats.get("total_tracked", 0),
                    "session_duration_sec": session_stats.get("session_duration_seconds", 0.0),
                    "avg_latency_ms": self.sysmon.get_average_latency(),
                })

            elapsed = time.perf_counter() - now
            sleep_needed = frame_interval - elapsed
            if sleep_needed > 0.002:
                time.sleep(sleep_needed)

    def _evaluate_adaptive_performance(self, last_infer_ms: float) -> None:
        """Automatically step down detection FPS under sustained high load if enabled."""
        if not self.config_manager or not self.config_manager.get("adaptive_performance", True):
            self._adaptive_fps_cap = None
            return
        sys_stats = self.sysmon.get_stats()
        cpu_high = sys_stats is not None and sys_stats.cpu_percent > 88.0
        if last_infer_ms > 180.0 or cpu_high:
            self._high_load_streak += 1
            if self._high_load_streak >= 3:
                base_fps = int(self.detector.get_model_info().get("detection_fps", 15))
                new_cap = max(5, base_fps // 2)
                if self._adaptive_fps_cap != new_cap:
                    self._adaptive_fps_cap = new_cap
                    logger.info("Adaptive performance: throttling detection FPS cap to %d", new_cap)
        else:
            self._high_load_streak = 0
            self._adaptive_fps_cap = None


# ---------------------------------------------------------------------------
# Setup Wizard Dialog (Shown on initial run or via Help menu)
# ---------------------------------------------------------------------------
class SetupWizard(QDialog):
    """8-step interactive initial configuration wizard."""

    def __init__(self, config_manager: ConfigManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.config_manager = config_manager
        self.setWindowTitle("Vision HUD — Quick Setup Wizard")
        self.setFixedSize(680, 520)
        self.setStyleSheet(APP_STYLESHEET)

        self.current_step = 0
        self.total_steps = 8
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 20)
        layout.setSpacing(16)

        # Header
        self.header_title = QLabel("Welcome to Vision HUD")
        self.header_title.setStyleSheet("font-size: 20px; font-weight: bold; color: #00d4ff;")
        self.header_subtitle = QLabel("Step 1 of 8: Platform Introduction")
        self.header_subtitle.setStyleSheet("color: #94a3b8; font-size: 12px;")
        layout.addWidget(self.header_title)
        layout.addWidget(self.header_subtitle)

        # Step Stack
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)

        # Build pages
        self._build_page_welcome()
        self._build_page_device_info()
        self._build_page_gpu()
        self._build_page_model()
        self._build_page_monitor()
        self._build_page_profile()
        self._build_page_hud()
        self._build_page_finish()

        # Navigation Buttons
        btn_bar = QHBoxLayout()
        self.back_btn = QPushButton("Back")
        self.back_btn.clicked.connect(self._prev_step)
        self.back_btn.setEnabled(False)

        self.next_btn = QPushButton("Next")
        self.next_btn.setObjectName("cyan_btn")
        self.next_btn.clicked.connect(self._next_step)

        self.cancel_btn = QPushButton("Skip Wizard")
        self.cancel_btn.clicked.connect(self.reject)

        btn_bar.addWidget(self.cancel_btn)
        btn_bar.addStretch()
        btn_bar.addWidget(self.back_btn)
        btn_bar.addWidget(self.next_btn)
        layout.addLayout(btn_bar)

    def _build_page_welcome(self) -> None:
        p = QWidget()
        v = QVBoxLayout(p)
        v.setSpacing(12)
        txt = QLabel(
            "<b>VISION HUD</b> is an enterprise-grade tactical Computer Vision HUD analytics system "
            "designed specifically for Windows 10 and Windows 11.<br><br>"
            "<b>Key Features:</b><br>"
            "• Transparent, click-through real-time HUD with tactical corner boxes.<br>"
            "• Person detection powered by Ultralytics YOLO & ByteTrack temporary ID tracking.<br>"
            "• Asynchronous attribute analysis: clothing color detection, face visibility & movement metrics.<br>"
            "• <b>Hardware Safety Guard:</b> Automatic Game & Anti-Cheat detection that pauses analytics "
            "whenever a protected competitive title or anti-cheat driver is active.<br>"
            "• 100% Local Processing: Zero cloud telemetry, zero image saving on disk."
        )
        txt.setWordWrap(True)
        txt.setStyleSheet("color: #cbd5e1; line-height: 140%;")
        v.addWidget(txt)
        v.addStretch()
        self.stack.addWidget(p)

    def _build_page_device_info(self) -> None:
        p = QWidget()
        v = QVBoxLayout(p)
        import platform
        import psutil
        total_ram_gb = psutil.virtual_memory().total / (1024**3)
        cpu_count = psutil.cpu_count(logical=True)
        txt = QLabel(
            f"<b>Operating System:</b> {platform.system()} {platform.release()} ({platform.version()})<br>"
            f"<b>Architecture:</b> {platform.machine()}<br>"
            f"<b>Python Version:</b> {platform.python_version()}<br>"
            f"<b>Logical CPU Cores:</b> {cpu_count}<br>"
            f"<b>System RAM:</b> {total_ram_gb:.1f} GB<br><br>"
            "Vision HUD will automatically calibrate thread allocations to your hardware specifications."
        )
        txt.setWordWrap(True)
        txt.setStyleSheet("color: #cbd5e1; line-height: 150%;")
        v.addWidget(txt)
        v.addStretch()
        self.stack.addWidget(p)

    def _build_page_gpu(self) -> None:
        p = QWidget()
        v = QVBoxLayout(p)
        gpu_detected = False
        gpu_name = "No CUDA GPU Detected (CPU Mode)"
        try:
            import torch
            if torch.cuda.is_available():
                gpu_detected = True
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            pass

        status_color = "#10b981" if gpu_detected else "#f59e0b"
        txt = QLabel(
            f"<b>Hardware Acceleration Status:</b><br>"
            f"<span style='color:{status_color}; font-size:15px; font-weight:bold;'>{gpu_name}</span><br><br>"
            "• <b>CUDA GPU:</b> Provides high-throughput inference with optional FP16 half-precision.<br>"
            "• <b>CPU Mode:</b> Uses multi-threaded CPU inference. Safe and optimized for laptops and workstations."
        )
        txt.setWordWrap(True)
        v.addWidget(txt)
        v.addStretch()
        self.stack.addWidget(p)

    def _build_page_model(self) -> None:
        p = QWidget()
        v = QVBoxLayout(p)
        v.addWidget(QLabel("Select Initial YOLO Detection Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "yolov8n-pose.pt (Nano Pose — Skeleton + Fast)",
            "yolov8s-pose.pt (Small Pose — Skeleton + Accurate)",
            "yolov8n.pt (Nano — Ultra Fast)",
            "yolov8s.pt (Small — Balanced)",
        ])
        v.addWidget(self.model_combo)

        lbl = QLabel(
            "<b>Confidence Threshold:</b><br>"
            "The minimum certainty required to register a person detection. "
            "Higher values prevent false positives; lower values detect distant subjects."
        )
        lbl.setWordWrap(True)
        v.addWidget(lbl)
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(20, 90)
        self.conf_slider.setValue(45)
        self.conf_val_lbl = QLabel("45%")
        self.conf_slider.valueChanged.connect(lambda val: self.conf_val_lbl.setText(f"{val}%"))
        h = QHBoxLayout()
        h.addWidget(self.conf_slider)
        h.addWidget(self.conf_val_lbl)
        v.addLayout(h)
        v.addStretch()
        self.stack.addWidget(p)

    def _build_page_monitor(self) -> None:
        p = QWidget()
        v = QVBoxLayout(p)
        v.addWidget(QLabel("Select Target Display for Screen Capture:"))
        self.mon_combo = QComboBox()
        mons = list_monitors()
        for m in mons:
            self.mon_combo.addItem(f"Monitor {m['index']}: {m['width']}x{m['height']} at ({m['left']},{m['top']})", m['index'])
        v.addWidget(self.mon_combo)
        note = QLabel(
            "Vision HUD supports multi-monitor workspaces. You can adjust the capture monitor "
            "or choose a custom Region of Interest at any time in the main settings tab."
        )
        note.setWordWrap(True)
        v.addWidget(note)
        v.addStretch()
        self.stack.addWidget(p)

    def _build_page_profile(self) -> None:
        p = QWidget()
        v = QVBoxLayout(p)
        v.addWidget(QLabel("Select Initial Performance Profile:"))
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(["LOW (Optimized for battery / budget CPUs)", "BALANCED (Recommended standard)", "HIGH (Workstations with NVIDIA CUDA GPUs)", "CUSTOM (Manual tuning)"])
        self.profile_combo.setCurrentIndex(1)
        v.addWidget(self.profile_combo)
        info = QLabel(
            "The performance profile automatically manages capture rate, inference resolution, and thread counts."
        )
        info.setWordWrap(True)
        v.addWidget(info)
        v.addStretch()
        self.stack.addWidget(p)

    def _build_page_hud(self) -> None:
        p = QWidget()
        v = QVBoxLayout(p)
        v.addWidget(QLabel("HUD Visual Theme:"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(list(HUD_THEMES.keys()))
        v.addWidget(self.theme_combo)

        v.addWidget(QLabel("HUD Scale:"))
        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setRange(70, 150)
        self.scale_slider.setValue(100)
        v.addWidget(self.scale_slider)

        v.addWidget(QLabel("Interface Language:"))
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("English", "en")
        self.lang_combo.addItem("Azərbaycan dili", "az")
        v.addWidget(self.lang_combo)
        v.addStretch()
        self.stack.addWidget(p)

    def _build_page_finish(self) -> None:
        p = QWidget()
        v = QVBoxLayout(p)
        txt = QLabel(
            "<b>Setup Complete!</b><br><br>"
            "Your preferences have been configured. When you click <b>'Finish & Launch'</b>, "
            "Vision HUD will open with the transparent Tactical Overlay ready.<br><br>"
            "<b>Quick Shortcut Reminders:</b><br>"
            "• <b>F8</b>: Show / Hide Tactical HUD Overlay<br>"
            "• <b>F9</b>: Safe Complete Application Shutdown<br>"
            "• <b>F10</b>: Pause / Resume Real-Time Analysis<br>"
            "• <b>F11</b>: Cycle HUD Visual Presets<br>"
            "• <b>Ctrl+Shift+H</b>: Open Main Control Panel<br>"
            "• <b>Ctrl+Shift+P</b>: Instant Emergency Pause"
        )
        txt.setWordWrap(True)
        txt.setStyleSheet("color: #cbd5e1; line-height: 150%;")
        v.addWidget(txt)
        v.addStretch()
        self.stack.addWidget(p)

    def _next_step(self) -> None:
        if self.current_step < self.total_steps - 1:
            self.current_step += 1
            self.stack.setCurrentIndex(self.current_step)
            self._update_step_labels()
        else:
            self._save_wizard_settings()
            self.accept()

    def _prev_step(self) -> None:
        if self.current_step > 0:
            self.current_step -= 1
            self.stack.setCurrentIndex(self.current_step)
            self._update_step_labels()

    def _update_step_labels(self) -> None:
        titles = [
            "Welcome to Vision HUD",
            "System Hardware Diagnostics",
            "GPU & Compute Engine",
            "YOLO Model Selection",
            "Display & Monitor Calibration",
            "Performance Profile",
            "HUD Appearance & Language",
            "Ready to Launch",
        ]
        self.header_title.setText(titles[self.current_step])
        self.header_subtitle.setText(f"Step {self.current_step + 1} of {self.total_steps}")
        self.back_btn.setEnabled(self.current_step > 0)
        self.next_btn.setText("Finish & Launch" if self.current_step == self.total_steps - 1 else "Next")

    def _save_wizard_settings(self) -> None:
        """Persist user selections into ConfigManager."""
        model_name = self.model_combo.currentText().split()[0]
        self.config_manager.set("model", model_name)
        self.config_manager.set("confidence", self.conf_slider.value() / 100.0)
        self.config_manager.set("monitor", self.mon_combo.currentData())

        profile_idx = self.profile_combo.currentIndex()
        profiles = ["LOW", "BALANCED", "HIGH", "CUSTOM"]
        self.config_manager.set("performance_profile", profiles[profile_idx])

        self.config_manager.set("theme", self.theme_combo.currentText())
        self.config_manager.set("hud_scale", self.scale_slider.value() / 100.0)
        self.config_manager.set("language", self.lang_combo.currentData())
        self.config_manager.set("first_run_completed", True)
        self.config_manager.save()


# ---------------------------------------------------------------------------
# Main Control Panel Window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    """Primary desktop control dashboard with modern dark styling,
    live telemetry, configuration editors, and game guard safety status.
    """

    def __init__(
        self,
        config_manager: ConfigManager,
        capture: ScreenCapture,
        detector: HumanDetector,
        tracker: TrackManager,
        attributes: AttributeAnalyzer,
        sysmon: SystemMonitor,
        guard: WindowGuard,
        inspector: Optional[OfflineInspector] = None,
        overlay: Optional[HUDOverlay] = None,
    ) -> None:
        super().__init__()
        self.config_manager = config_manager
        self.capture = capture
        self.detector = detector
        self.tracker = tracker
        self.attributes = attributes
        self.sysmon = sysmon
        self.guard = guard
        self.inspector = inspector
        self.overlay = overlay

        # Analysis worker engine
        self.engine = AnalysisEngine(
            capture=self.capture,
            detector=self.detector,
            tracker=self.tracker,
            attributes=self.attributes,
            sysmon=self.sysmon,
            guard=self.guard,
            inspector=self.inspector,
            config_manager=self.config_manager,
            parent=self,
        )

        self.setWindowTitle(f"{APP_NAME} — Control Dashboard v{APP_VERSION}")
        self.resize(1180, 760)
        self.setMinimumSize(980, 620)
        self.setStyleSheet(APP_STYLESHEET)

        # Wire up engine signals
        self.engine.detections_ready.connect(self._on_detections_ready)
        self.engine.tactical_ready.connect(self._on_tactical_ready)
        self.engine.stats_ready.connect(self._on_stats_ready)
        self.engine.guard_status_changed.connect(self._on_guard_status_changed)
        self.engine.error_occurred.connect(self._on_error)

        self._init_ui()
        self._setup_shortcuts()
        self._setup_tray_icon()

        # UI refresh timer for system metrics
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._refresh_system_telemetry)
        self.ui_timer.start(1000)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _init_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("central_widget")
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(16, 16, 16, 14)
        main_layout.setSpacing(12)

        # Header Title Bar
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_lbl = QLabel(f"<b>{APP_NAME.upper()}</b>")
        title_lbl.setStyleSheet("font-size: 18px; font-weight: 800; color: #00d4ff; letter-spacing: 1px;")
        sub_lbl = QLabel("Professional Real-Time Computer Vision Analytics Platform")
        sub_lbl.setStyleSheet("font-size: 11px; color: #94a3b8;")
        title_box.addWidget(title_lbl)
        title_box.addWidget(sub_lbl)
        header.addLayout(title_box)
        header.addStretch()

        # Status badge
        self.guard_badge = QLabel("GUARD: SAFE")
        self.guard_badge.setStyleSheet(
            "background-color: #064e3b; color: #34d399; font-weight: bold; "
            "padding: 6px 14px; border-radius: 6px; border: 1px solid #059669;"
        )
        header.addWidget(self.guard_badge)
        main_layout.addLayout(header)

        # Tabs
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 1)

        self._create_dashboard_tab()
        self._create_analytics_tab()
        self._create_settings_tab()
        self._create_diagnostics_tab()
        self._create_protected_tab()
        self._create_about_tab()

        # Global Bottom Control Bar
        bot_bar = QHBoxLayout()
        bot_bar.setSpacing(10)

        self.start_btn = QPushButton("Start Analysis")
        self.start_btn.setObjectName("start_btn")
        self.start_btn.setIcon(_make_vector_icon("play", "#34d399"))
        self.start_btn.clicked.connect(self.start_analysis)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setObjectName("pause_btn")
        self.pause_btn.setIcon(_make_vector_icon("pause", "#fbbf24"))
        self.pause_btn.clicked.connect(self.pause_analysis)
        self.pause_btn.setEnabled(False)

        self.resume_btn = QPushButton("Resume")
        self.resume_btn.setObjectName("cyan_btn")
        self.resume_btn.setIcon(_make_vector_icon("resume", "#00d4ff"))
        self.resume_btn.clicked.connect(self.resume_analysis)
        self.resume_btn.setEnabled(False)

        self.stop_btn = QPushButton("Stop Analysis")
        self.stop_btn.setObjectName("stop_btn")
        self.stop_btn.setIcon(_make_vector_icon("stop", "#f87171"))
        self.stop_btn.clicked.connect(self.stop_analysis)
        self.stop_btn.setEnabled(False)

        self.toggle_hud_btn = QPushButton("Hide HUD (F8)")
        self.toggle_hud_btn.setIcon(_make_vector_icon("eye", "#00d4ff"))
        self.toggle_hud_btn.clicked.connect(self.toggle_hud)

        self.wizard_btn = QPushButton("Setup Wizard")
        self.wizard_btn.setIcon(_make_vector_icon("gear", "#cbd5e1"))
        self.wizard_btn.clicked.connect(self._open_wizard)

        self.exit_btn = QPushButton("Exit (F9)")
        self.exit_btn.setIcon(_make_vector_icon("clear", "#f87171"))
        self.exit_btn.clicked.connect(self.safe_exit)

        bot_bar.addWidget(self.start_btn)
        bot_bar.addWidget(self.pause_btn)
        bot_bar.addWidget(self.resume_btn)
        bot_bar.addWidget(self.stop_btn)
        bot_bar.addSpacing(12)
        bot_bar.addWidget(self.toggle_hud_btn)
        bot_bar.addStretch()
        bot_bar.addWidget(self.wizard_btn)
        bot_bar.addWidget(self.exit_btn)

        main_layout.addLayout(bot_bar)

    def _create_dashboard_tab(self) -> None:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        # Left Column: State Cards
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        # App Status Card
        state_grp = QGroupBox("APPLICATION STATUS")
        sg_layout = QVBoxLayout(state_grp)
        self.app_state_val = QLabel("● STOPPED")
        self.app_state_val.setStyleSheet("font-size: 16px; font-weight: bold; color: #ef4444;")
        sg_layout.addWidget(self.app_state_val)

        self.det_state_val = QLabel("Detection Engine: Idle")
        self.det_state_val.setStyleSheet("color: #94a3b8;")
        sg_layout.addWidget(self.det_state_val)

        self.cap_source_val = QLabel(f"Capture Source: Monitor {self.config_manager.get('monitor', 0)}")
        self.cap_source_val.setStyleSheet("color: #94a3b8;")
        sg_layout.addWidget(self.cap_source_val)
        left_col.addWidget(state_grp)

        # Game Guard Card
        guard_grp = QGroupBox("SAFETY WINDOW GUARD")
        gg_layout = QVBoxLayout(guard_grp)
        self.guard_info_lbl = QLabel(
            "<b>Status:</b> ACTIVE MONITORING<br>"
            "Foreground windows and anti-cheat drivers are continuously scanned."
        )
        self.guard_info_lbl.setWordWrap(True)
        self.guard_info_lbl.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        gg_layout.addWidget(self.guard_info_lbl)
        left_col.addWidget(guard_grp)

        # Quick Actions Card
        act_grp = QGroupBox("QUICK SHORTCUTS")
        ag_layout = QVBoxLayout(act_grp)
        sc_lbl = QLabel(
            "<b>F8:</b> Toggle Tactical HUD<br>"
            "<b>F9:</b> Safe App Exit<br>"
            "<b>F10:</b> Pause / Resume<br>"
            "<b>F11:</b> Cycle HUD Theme<br>"
            "<b>Ctrl+Shift+H:</b> Show Dashboard<br>"
            "<b>Ctrl+Shift+P:</b> Emergency Pause"
        )
        sc_lbl.setStyleSheet("color: #94a3b8; font-size: 12px; line-height: 140%;")
        ag_layout.addWidget(sc_lbl)
        left_col.addWidget(act_grp)
        left_col.addStretch()

        layout.addLayout(left_col, 1)

        # Right Column: Real-Time Telemetry Metrics Grid
        right_col = QVBoxLayout()
        metrics_grp = QGroupBox("REAL-TIME SYSTEM & PIPELINE TELEMETRY")
        mg_layout = QGridLayout(metrics_grp)
        mg_layout.setSpacing(14)

        # Metric 1: Capture FPS
        mg_layout.addWidget(QLabel("Capture Rate:"), 0, 0)
        self.cap_fps_lbl = QLabel("0.0 FPS")
        self.cap_fps_lbl.setStyleSheet("color: #00d4ff; font-weight: bold; font-size: 14px;")
        mg_layout.addWidget(self.cap_fps_lbl, 0, 1)

        # Metric 2: Detection FPS
        mg_layout.addWidget(QLabel("Inference Rate:"), 0, 2)
        self.det_fps_lbl = QLabel("0.0 FPS")
        self.det_fps_lbl.setStyleSheet("color: #00d4ff; font-weight: bold; font-size: 14px;")
        mg_layout.addWidget(self.det_fps_lbl, 0, 3)

        # Metric 3: Active Tracks
        mg_layout.addWidget(QLabel("Active Tracks:"), 1, 0)
        self.tracks_count_lbl = QLabel("0 persons")
        self.tracks_count_lbl.setStyleSheet("color: #10b981; font-weight: bold; font-size: 14px;")
        mg_layout.addWidget(self.tracks_count_lbl, 1, 1)

        # Metric 4: Latency
        mg_layout.addWidget(QLabel("Detection Latency:"), 1, 2)
        self.latency_lbl = QLabel("0.0 ms")
        self.latency_lbl.setStyleSheet("color: #f59e0b; font-weight: bold; font-size: 14px;")
        mg_layout.addWidget(self.latency_lbl, 1, 3)

        # Metric 5: CPU Usage Bar
        mg_layout.addWidget(QLabel("CPU Load:"), 2, 0)
        self.cpu_bar = QProgressBar()
        self.cpu_bar.setRange(0, 100)
        self.cpu_bar.setValue(0)
        mg_layout.addWidget(self.cpu_bar, 2, 1, 1, 3)

        # Metric 6: RAM Usage Bar
        mg_layout.addWidget(QLabel("RAM Load:"), 3, 0)
        self.ram_bar = QProgressBar()
        self.ram_bar.setRange(0, 100)
        self.ram_bar.setValue(0)
        mg_layout.addWidget(self.ram_bar, 3, 1, 1, 3)

        # Metric 7: Device & Model
        mg_layout.addWidget(QLabel("Current Model:"), 4, 0)
        self.model_lbl = QLabel(str(self.config_manager.get("model", "yolov8n.pt")))
        self.model_lbl.setStyleSheet("color: #ffffff; font-weight: 600;")
        mg_layout.addWidget(self.model_lbl, 4, 1)

        mg_layout.addWidget(QLabel("Compute Device:"), 4, 2)
        self.device_lbl = QLabel("CPU / AUTO")
        self.device_lbl.setStyleSheet("color: #ffffff; font-weight: 600;")
        mg_layout.addWidget(self.device_lbl, 4, 3)

        # Metric 8: GPU Details
        mg_layout.addWidget(QLabel("GPU Status:"), 5, 0)
        self.gpu_lbl = QLabel("Checking GPU...")
        self.gpu_lbl.setStyleSheet("color: #94a3b8;")
        mg_layout.addWidget(self.gpu_lbl, 5, 1, 1, 3)

        right_col.addWidget(metrics_grp)

        # Session Overview Summary Card
        sess_grp = QGroupBox("SESSION ANALYTICS OVERVIEW")
        s_layout = QHBoxLayout(sess_grp)
        self.sess_total_lbl = QLabel("Total Detected: <b>0</b>")
        self.sess_duration_lbl = QLabel("Session Duration: <b>00:00:00</b>")
        s_layout.addWidget(self.sess_total_lbl)
        s_layout.addWidget(self.sess_duration_lbl)
        right_col.addWidget(sess_grp)
        right_col.addStretch()

        layout.addLayout(right_col, 2)
        self.tabs.addTab(tab, "DASHBOARD")

    def _create_analytics_tab(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(12)

        # Summary telemetry row
        summary_grp = QGroupBox("LIVE SESSION BREAKDOWN")
        sum_grid = QGridLayout(summary_grp)
        self.an_active_lbl = QLabel("Active Tracks: 0")
        self.an_total_lbl = QLabel("Total Session Detections: 0")
        self.an_conf_lbl = QLabel("Mean Confidence: 0.0%")
        self.an_last_lbl = QLabel("Last Update: --:--:--")
        self.an_movement_lbl = QLabel("Movement Distribution: None")
        self.an_colors_lbl = QLabel("Dominant Clothing Colors: None")
        sum_grid.addWidget(self.an_active_lbl, 0, 0)
        sum_grid.addWidget(self.an_total_lbl, 0, 1)
        sum_grid.addWidget(self.an_conf_lbl, 0, 2)
        sum_grid.addWidget(self.an_last_lbl, 0, 3)
        sum_grid.addWidget(self.an_movement_lbl, 1, 0, 1, 2)
        sum_grid.addWidget(self.an_colors_lbl, 1, 2, 1, 2)
        v.addWidget(summary_grp)

        # Live Table + Event Timeline Splitter
        splitter = QSplitter(Qt.Vertical)
        tbl_wrap = QWidget()
        tbl_v = QVBoxLayout(tbl_wrap)
        tbl_v.setContentsMargins(0, 0, 0, 0)
        tbl_v.addWidget(QLabel("<b>ACTIVE TRACKS, POSE & ATTRIBUTE TELEMETRY:</b>"))
        self.table = QTableWidget()
        self.table.setColumnCount(10)
        self.table.setHorizontalHeaderLabels([
            "Track ID", "Conf", "Posture", "Action", "Held Item",
            "Upper Color", "Lower Color", "Face", "Movement", "Dwell"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tbl_v.addWidget(self.table, 1)
        splitter.addWidget(tbl_wrap)

        evt_wrap = QWidget()
        evt_v = QVBoxLayout(evt_wrap)
        evt_v.setContentsMargins(0, 6, 0, 0)
        evt_v.addWidget(QLabel("<b>LIVE EVENT TIMELINE (ANONYMOUS ALERTS):</b>"))
        self.event_log = QListWidget()
        self.event_log.setMaximumHeight(150)
        evt_v.addWidget(self.event_log)
        splitter.addWidget(evt_wrap)
        v.addWidget(splitter, 1)

        # Analytics Export Bar
        exp_bar = QHBoxLayout()
        self.export_csv_btn = QPushButton("Export Anonymous Session CSV")
        self.export_csv_btn.setIcon(_make_vector_icon("export", "#00d4ff"))
        self.export_csv_btn.clicked.connect(self._export_session_data)
        self.clear_table_btn = QPushButton("Clear Session Tracks")
        self.clear_table_btn.setIcon(_make_vector_icon("clear", "#f87171"))
        self.clear_table_btn.clicked.connect(self._clear_session_tracks)

        exp_bar.addWidget(self.export_csv_btn)
        exp_bar.addWidget(self.clear_table_btn)
        exp_bar.addStretch()
        v.addLayout(exp_bar)

        self.tabs.addTab(tab, "LIVE ANALYTICS")

    def _create_settings_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)

        # Group 1: Detection & Performance
        det_grp = QGroupBox("DETECTION, MODEL & PERFORMANCE PROFILE")
        dg = QGridLayout(det_grp)
        dg.addWidget(QLabel("YOLO Model:"), 0, 0)
        self.set_model_combo = QComboBox()
        self.set_model_combo.addItems(SUPPORTED_MODELS)
        self.set_model_combo.setCurrentText(str(self.config_manager.get("model", "yolov8n.pt")))
        dg.addWidget(self.set_model_combo, 0, 1)

        dg.addWidget(QLabel("Performance Profile:"), 0, 2)
        self.set_profile_combo = QComboBox()
        self.set_profile_combo.addItems(list(PERFORMANCE_PROFILES.keys()))
        self.set_profile_combo.setCurrentText(str(self.config_manager.get("performance_profile", "BALANCED")))
        self.set_profile_combo.currentTextChanged.connect(self._on_profile_changed)
        dg.addWidget(self.set_profile_combo, 0, 3)

        dg.addWidget(QLabel("Confidence Threshold:"), 1, 0)
        self.set_conf_spin = QDoubleSpinBox()
        self.set_conf_spin.setRange(0.10, 0.99)
        self.set_conf_spin.setSingleStep(0.05)
        self.set_conf_spin.setValue(float(self.config_manager.get("confidence", 0.45)))
        dg.addWidget(self.set_conf_spin, 1, 1)

        dg.addWidget(QLabel("IoU NMS Threshold:"), 1, 2)
        self.set_iou_spin = QDoubleSpinBox()
        self.set_iou_spin.setRange(0.10, 0.95)
        self.set_iou_spin.setSingleStep(0.05)
        self.set_iou_spin.setValue(float(self.config_manager.get("iou", 0.45)))
        dg.addWidget(self.set_iou_spin, 1, 3)

        dg.addWidget(QLabel("Detection FPS Limit:"), 2, 0)
        self.set_det_fps_spin = QSpinBox()
        self.set_det_fps_spin.setRange(1, 60)
        self.set_det_fps_spin.setValue(int(self.config_manager.get("detection_fps", 15)))
        dg.addWidget(self.set_det_fps_spin, 2, 1)

        dg.addWidget(QLabel("Input Resolution (px):"), 2, 2)
        self.set_input_size_combo = QComboBox()
        for res in (320, 480, 640, 800, 960):
            self.set_input_size_combo.addItem(f"{res}px", res)
        cur_isz = int(self.config_manager.get("input_size", 640))
        idx_isz = self.set_input_size_combo.findData(cur_isz)
        if idx_isz >= 0:
            self.set_input_size_combo.setCurrentIndex(idx_isz)
        dg.addWidget(self.set_input_size_combo, 2, 3)

        dg.addWidget(QLabel("Compute Device:"), 3, 0)
        self.set_device_combo = QComboBox()
        self.set_device_combo.addItems(["auto", "cuda", "cpu"])
        self.set_device_combo.setCurrentText(str(self.config_manager.get("device", "auto")))
        dg.addWidget(self.set_device_combo, 3, 1)

        self.set_fp16_chk = QCheckBox("Enable FP16 (CUDA)")
        self.set_fp16_chk.setChecked(bool(self.config_manager.get("fp16", False)))
        dg.addWidget(self.set_fp16_chk, 3, 2)

        self.set_adaptive_chk = QCheckBox("Adaptive Auto-Throttle")
        self.set_adaptive_chk.setChecked(bool(self.config_manager.get("adaptive_performance", True)))
        dg.addWidget(self.set_adaptive_chk, 3, 3)
        layout.addWidget(det_grp)

        # Group 2: Video Source, Capture & Region of Interest
        cap_grp = QGroupBox("VIDEO SOURCE, CAPTURE & REGION OF INTEREST (ROI)")
        cg = QGridLayout(cap_grp)

        cg.addWidget(QLabel("Input Source:"), 0, 0)
        self.set_source_combo = QComboBox()
        self.set_source_combo.addItem("Desktop Screen (MSS)", "screen")
        self.set_source_combo.addItem("Live Webcam", "webcam")
        self.set_source_combo.addItem("Local Video File", "video")
        cur_src = str(self.config_manager.get("source_type", "screen"))
        src_idx = self.set_source_combo.findData(cur_src)
        if src_idx >= 0:
            self.set_source_combo.setCurrentIndex(src_idx)
        cg.addWidget(self.set_source_combo, 0, 1)

        cg.addWidget(QLabel("Webcam Index:"), 0, 2)
        self.set_cam_spin = QSpinBox()
        self.set_cam_spin.setRange(0, 8)
        self.set_cam_spin.setValue(int(self.config_manager.get("webcam_index", 0)))
        cg.addWidget(self.set_cam_spin, 0, 3)

        cg.addWidget(QLabel("Video File:"), 1, 0)
        self.set_video_edit = QLineEdit(str(self.config_manager.get("video_path", "")))
        self.set_video_edit.setPlaceholderText("Select .mp4 / .avi / .mkv file...")
        cg.addWidget(self.set_video_edit, 1, 1, 1, 2)
        browse_vid_btn = QPushButton("Browse Video")
        browse_vid_btn.clicked.connect(self._browse_video_file)
        cg.addWidget(browse_vid_btn, 1, 3)

        cg.addWidget(QLabel("Capture Monitor:"), 2, 0)
        self.set_mon_combo = QComboBox()
        for m in list_monitors():
            lbl = (
                f"All Monitors ({m['width']}x{m['height']})"
                if m["index"] == -1
                else f"Monitor {m['index'] + 1} ({m['width']}x{m['height']})"
            )
            self.set_mon_combo.addItem(lbl, m["index"])
        cur_mon = int(self.config_manager.get("monitor", 0))
        mon_idx_match = self.set_mon_combo.findData(cur_mon)
        if mon_idx_match >= 0:
            self.set_mon_combo.setCurrentIndex(mon_idx_match)
        cg.addWidget(self.set_mon_combo, 2, 1)

        cg.addWidget(QLabel("Target Capture FPS:"), 2, 2)
        self.set_fps_spin = QSpinBox()
        self.set_fps_spin.setRange(5, 60)
        self.set_fps_spin.setValue(int(self.config_manager.get("capture_fps", 30)))
        cg.addWidget(self.set_fps_spin, 2, 3)

        self.set_roi_chk = QCheckBox("Enable Custom Capture Region (ROI)")
        roi_val = self.config_manager.get("capture_region", None)
        self.set_roi_chk.setChecked(roi_val is not None)
        cg.addWidget(self.set_roi_chk, 3, 0, 1, 2)

        roi_box = QHBoxLayout()
        rx, ry, rw, rh = roi_val if (isinstance(roi_val, (list, tuple)) and len(roi_val) == 4) else (0, 0, 1280, 720)
        self.set_roi_x = QSpinBox(); self.set_roi_x.setRange(0, 7680); self.set_roi_x.setValue(int(rx)); self.set_roi_x.setPrefix("X:")
        self.set_roi_y = QSpinBox(); self.set_roi_y.setRange(0, 4320); self.set_roi_y.setValue(int(ry)); self.set_roi_y.setPrefix("Y:")
        self.set_roi_w = QSpinBox(); self.set_roi_w.setRange(128, 7680); self.set_roi_w.setValue(int(rw)); self.set_roi_w.setPrefix("W:")
        self.set_roi_h = QSpinBox(); self.set_roi_h.setRange(128, 4320); self.set_roi_h.setValue(int(rh)); self.set_roi_h.setPrefix("H:")
        for w_spin in (self.set_roi_x, self.set_roi_y, self.set_roi_w, self.set_roi_h):
            roi_box.addWidget(w_spin)
        cg.addLayout(roi_box, 3, 2, 1, 2)
        layout.addWidget(cap_grp)

        # Group 2B: Offline AI & Tactical Layers
        ai_grp = QGroupBox("OFFLINE AI MODULES, TACTICAL LAYERS & RESTRICTED ZONE")
        ag = QGridLayout(ai_grp)
        self.set_obj_det_chk = QCheckBox("Multi-Object & Held-Item AI")
        self.set_obj_det_chk.setChecked(bool(self.config_manager.get("object_detection_enabled", True)))
        ag.addWidget(self.set_obj_det_chk, 0, 0)

        self.set_cursor_chk = QCheckBox("Offline Cursor AI Object Scanner")
        self.set_cursor_chk.setChecked(bool(self.config_manager.get("cursor_inspect_enabled", True)))
        ag.addWidget(self.set_cursor_chk, 0, 1)

        self.set_vlm_chk = QCheckBox("Local Ollama VLM (127.0.0.1:11434)")
        self.set_vlm_chk.setChecked(bool(self.config_manager.get("offline_vlm_enabled", False)))
        ag.addWidget(self.set_vlm_chk, 0, 2)

        self.set_vlm_model_edit = QLineEdit(str(self.config_manager.get("offline_vlm_model", "llava")))
        self.set_vlm_model_edit.setPlaceholderText("Ollama vision model (e.g. llava, qwen2.5vl)")
        ag.addWidget(self.set_vlm_model_edit, 0, 3)

        self.set_skel_chk = QCheckBox("17-Pt Pose Skeleton")
        self.set_skel_chk.setChecked(bool(self.config_manager.get("show_skeleton", True)))
        ag.addWidget(self.set_skel_chk, 1, 0)

        self.set_reticle_chk = QCheckBox("Target Lock Reticle & Scanline")
        self.set_reticle_chk.setChecked(bool(self.config_manager.get("show_reticle", True)))
        ag.addWidget(self.set_reticle_chk, 1, 1)

        self.set_vel_chk = QCheckBox("Velocity Vector Arrow")
        self.set_vel_chk.setChecked(bool(self.config_manager.get("show_velocity_vector", True)))
        ag.addWidget(self.set_vel_chk, 1, 2)

        self.set_prox_chk = QCheckBox("Crowd Proximity Connectors")
        self.set_prox_chk.setChecked(bool(self.config_manager.get("show_proximity_lines", True)))
        ag.addWidget(self.set_prox_chk, 1, 3)

        self.set_dwell_chk = QCheckBox("Dwell Time Timer")
        self.set_dwell_chk.setChecked(bool(self.config_manager.get("show_dwell_time", True)))
        ag.addWidget(self.set_dwell_chk, 2, 0)

        self.set_audio_chk = QCheckBox("Tactical Audio Alert Beeps")
        self.set_audio_chk.setChecked(bool(self.config_manager.get("audio_alerts", False)))
        ag.addWidget(self.set_audio_chk, 2, 1)

        self.set_zone_chk = QCheckBox("Virtual Restricted Zone")
        self.set_zone_chk.setChecked(bool(self.config_manager.get("zone_enabled", False)))
        ag.addWidget(self.set_zone_chk, 2, 2)

        z_rect = self.config_manager.get("zone_rect", [200, 180, 620, 560])
        zx1, zy1, zx2, zy2 = z_rect if (isinstance(z_rect, (list, tuple)) and len(z_rect) == 4) else (200, 180, 620, 560)
        z_box = QHBoxLayout()
        self.set_zx1 = QSpinBox(); self.set_zx1.setRange(0, 7680); self.set_zx1.setValue(int(zx1)); self.set_zx1.setPrefix("X1:")
        self.set_zy1 = QSpinBox(); self.set_zy1.setRange(0, 4320); self.set_zy1.setValue(int(zy1)); self.set_zy1.setPrefix("Y1:")
        self.set_zx2 = QSpinBox(); self.set_zx2.setRange(20, 7680); self.set_zx2.setValue(int(zx2)); self.set_zx2.setPrefix("X2:")
        self.set_zy2 = QSpinBox(); self.set_zy2.setRange(20, 4320); self.set_zy2.setValue(int(zy2)); self.set_zy2.setPrefix("Y2:")
        for zs in (self.set_zx1, self.set_zy1, self.set_zx2, self.set_zy2):
            z_box.addWidget(zs)
        ag.addLayout(z_box, 2, 3)
        layout.addWidget(ai_grp)

        # Group 3: HUD Customization
        hud_grp = QGroupBox("HUD OVERLAY CUSTOMIZATION")
        hg = QGridLayout(hud_grp)
        hg.addWidget(QLabel("Theme Preset:"), 0, 0)
        self.set_theme_combo = QComboBox()
        self.set_theme_combo.addItems(list(HUD_THEMES.keys()))
        self.set_theme_combo.setCurrentText(str(self.config_manager.get("theme", "Tactical")))
        hg.addWidget(self.set_theme_combo, 0, 1)

        hg.addWidget(QLabel("HUD Scale (0.5 - 2.0):"), 0, 2)
        self.set_scale_spin = QDoubleSpinBox()
        self.set_scale_spin.setRange(0.5, 2.0)
        self.set_scale_spin.setSingleStep(0.1)
        self.set_scale_spin.setValue(float(self.config_manager.get("hud_scale", 1.0)))
        hg.addWidget(self.set_scale_spin, 0, 3)

        hg.addWidget(QLabel("Panel Opacity (0.2 - 1.0):"), 1, 0)
        self.set_opacity_spin = QDoubleSpinBox()
        self.set_opacity_spin.setRange(0.2, 1.0)
        self.set_opacity_spin.setSingleStep(0.05)
        self.set_opacity_spin.setValue(float(self.config_manager.get("hud_opacity", 0.85)))
        hg.addWidget(self.set_opacity_spin, 1, 1)

        hg.addWidget(QLabel("Box Thickness (px):"), 1, 2)
        self.set_thickness_spin = QSpinBox()
        self.set_thickness_spin.setRange(1, 6)
        self.set_thickness_spin.setValue(int(self.config_manager.get("box_thickness", 2)))
        hg.addWidget(self.set_thickness_spin, 1, 3)

        hg.addWidget(QLabel("Corner Length (px):"), 2, 0)
        self.set_corner_spin = QSpinBox()
        self.set_corner_spin.setRange(8, 48)
        self.set_corner_spin.setValue(int(self.config_manager.get("corner_length", 20)))
        hg.addWidget(self.set_corner_spin, 2, 1)

        hg.addWidget(QLabel("Panel Width (px):"), 2, 2)
        self.set_panel_w_spin = QSpinBox()
        self.set_panel_w_spin.setRange(160, 360)
        self.set_panel_w_spin.setValue(int(self.config_manager.get("panel_width", 220)))
        hg.addWidget(self.set_panel_w_spin, 2, 3)

        hg.addWidget(QLabel("Font Size (pt):"), 3, 0)
        self.set_font_spin = QSpinBox()
        self.set_font_spin.setRange(8, 20)
        self.set_font_spin.setValue(int(self.config_manager.get("font_size", 11)))
        hg.addWidget(self.set_font_spin, 3, 1)

        hg.addWidget(QLabel("Animation Speed:"), 3, 2)
        self.set_anim_spin = QDoubleSpinBox()
        self.set_anim_spin.setRange(0.2, 3.0)
        self.set_anim_spin.setSingleStep(0.2)
        self.set_anim_spin.setValue(float(self.config_manager.get("animation_speed", 1.0)))
        hg.addWidget(self.set_anim_spin, 3, 3)

        hg.addWidget(QLabel("Language:"), 4, 0)
        self.set_lang_combo = QComboBox()
        self.set_lang_combo.addItem("English", "en")
        self.set_lang_combo.addItem("Azərbaycan dili", "az")
        self.set_lang_combo.setCurrentIndex(0 if self.config_manager.get("language", "en") == "en" else 1)
        hg.addWidget(self.set_lang_combo, 4, 1)

        self.set_show_labels = QCheckBox("Show Detection Labels")
        self.set_show_labels.setChecked(bool(self.config_manager.get("show_labels", True)))
        hg.addWidget(self.set_show_labels, 4, 2)

        self.set_show_panel = QCheckBox("Show Info Cards")
        self.set_show_panel.setChecked(bool(self.config_manager.get("show_panel", True)))
        hg.addWidget(self.set_show_panel, 4, 3)

        self.set_show_conf = QCheckBox("Show Confidence Badges")
        self.set_show_conf.setChecked(bool(self.config_manager.get("show_confidence", True)))
        hg.addWidget(self.set_show_conf, 5, 0, 1, 2)

        self.set_show_trails = QCheckBox("Show Short-Term Movement Trails")
        self.set_show_trails.setChecked(bool(self.config_manager.get("show_trails", True)))
        hg.addWidget(self.set_show_trails, 5, 2, 1, 2)
        layout.addWidget(hud_grp)

        # Buttons
        btn_box = QHBoxLayout()
        save_btn = QPushButton("Save & Apply Settings")
        save_btn.setObjectName("cyan_btn")
        save_btn.setIcon(_make_vector_icon("save", "#00d4ff"))
        save_btn.clicked.connect(self._save_settings)
        reset_btn = QPushButton("Reset Defaults")
        reset_btn.setIcon(_make_vector_icon("reset", "#cbd5e1"))
        reset_btn.clicked.connect(self._reset_settings)
        btn_box.addWidget(save_btn)
        btn_box.addWidget(reset_btn)
        btn_box.addStretch()
        layout.addLayout(btn_box)
        layout.addStretch()

        scroll.setWidget(container)
        self.tabs.addTab(scroll, "SETTINGS")

    def _create_diagnostics_tab(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(14, 14, 14, 14)
        v.setSpacing(12)

        grp = QGroupBox("SUBSYSTEM & WORKER HEALTH DIAGNOSTICS")
        grid = QGridLayout(grp)
        grid.setSpacing(12)

        self.diag_capture_lbl = QLabel("Capture Engine: Idle")
        self.diag_model_lbl = QLabel("YOLO Model: Not loaded")
        self.diag_gpu_lbl = QLabel("GPU Compute: Checking...")
        self.diag_tracker_lbl = QLabel("Tracker Session: 0 active / 0 total")
        self.diag_overlay_lbl = QLabel("HUD Overlay: Ready")
        self.diag_guard_lbl = QLabel("Window Guard: Monitoring")

        labels = [
            ("Screen Capture:", self.diag_capture_lbl),
            ("Detection Model:", self.diag_model_lbl),
            ("GPU / CUDA:", self.diag_gpu_lbl),
            ("Tracking Engine:", self.diag_tracker_lbl),
            ("HUD Overlay:", self.diag_overlay_lbl),
            ("Game Guard:", self.diag_guard_lbl),
        ]
        for row, (title, lbl) in enumerate(labels):
            t_lbl = QLabel(f"<b>{title}</b>")
            t_lbl.setStyleSheet("color: #94a3b8;")
            lbl.setStyleSheet("color: #e2e8f0;")
            grid.addWidget(t_lbl, row, 0)
            grid.addWidget(lbl, row, 1)

        v.addWidget(grp)
        v.addStretch()
        self.tabs.addTab(tab, "DIAGNOSTICS")

    def _create_protected_tab(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(14, 14, 14, 14)
        v.setSpacing(12)

        info = QLabel(
            "<b>PROTECTED GAME & ANTI-CHEAT PROCESS PROTECTION</b><br>"
            "To safeguard competitive integrity and prevent interference with anti-cheat software "
            "(Vanguard, BattlEye, EasyAntiCheat, etc.), Vision HUD instantly pauses all computer vision "
            "analysis when any protected game or anti-cheat driver is active."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #cbd5e1; line-height: 140%;")
        v.addWidget(info)

        self.proc_list = QListWidget()
        self._refresh_protected_process_list()
        v.addWidget(self.proc_list, 1)

        add_box = QHBoxLayout()
        self.new_proc_input = QLineEdit()
        self.new_proc_input.setPlaceholderText("Enter process executable name (e.g. game.exe)...")
        add_btn = QPushButton("Add Process")
        add_btn.setIcon(_make_vector_icon("plus", "#10b981"))
        add_btn.clicked.connect(self._add_protected_process)
        del_btn = QPushButton("Remove Selected")
        del_btn.setIcon(_make_vector_icon("minus", "#ef4444"))
        del_btn.clicked.connect(self._remove_protected_process)

        add_box.addWidget(self.new_proc_input)
        add_box.addWidget(add_btn)
        add_box.addWidget(del_btn)
        v.addLayout(add_box)

        self.tabs.addTab(tab, "PROTECTED WINDOWS")

    def _create_about_tab(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(20, 20, 20, 20)
        v.setSpacing(14)

        t_lbl = QLabel(f"<b>{APP_NAME} — Professional Edition</b>")
        t_lbl.setStyleSheet("font-size: 20px; color: #00d4ff; font-weight: bold;")
        v.addWidget(t_lbl)

        v_lbl = QLabel(f"Version: {APP_VERSION} | Windows 10/11 Architecture")
        v_lbl.setStyleSheet("color: #94a3b8;")
        v.addWidget(v_lbl)

        import platform
        py_ver = platform.python_version()
        cv_ver = "N/A"
        torch_ver = "N/A"
        try:
            import cv2
            cv_ver = cv2.__version__
        except Exception:
            pass
        try:
            import torch
            torch_ver = f"{torch.__version__} (CUDA: {torch.cuda.is_available()})"
        except Exception:
            pass
        cur_model = str(self.config_manager.get("model", "yolov8n.pt"))

        about_text = (
            "<b>VISION HUD</b> provides non-invasive tactical heads-up display overlays powered by "
            "modern deep-learning computer vision. Built from the ground up with a multi-threaded "
            "architecture separating screen capture, neural inference, ByteTrack association, and PyQt5 rendering.<br><br>"
            f"<b>Runtime Environment:</b><br>"
            f"• Python: {py_ver}<br>"
            f"• OpenCV: {cv_ver}<br>"
            f"• PyTorch: {torch_ver}<br>"
            f"• Active YOLO Model: {cur_model}<br><br>"
            "<b>Privacy & Compliance Notice:</b><br>"
            "• All computation takes place 100% locally on your device.<br>"
            "• No video, raw frames, or face images are uploaded to the internet or written to disk.<br>"
            "• No facial recognition, biometrics, or demographic profiling are performed.<br>"
            "• Tracking identifiers are strictly temporary and erased upon session completion.<br><br>"
            "<b>Technology Stack:</b> Python 3.11, PyQt5, OpenCV, Ultralytics YOLO, PyTorch, ByteTrack, MSS, psutil."
        )
        about_box = QLabel(about_text)
        about_box.setWordWrap(True)
        about_box.setStyleSheet("color: #cbd5e1; font-size: 13px; line-height: 150%;")
        v.addWidget(about_box)
        v.addStretch()

        self.tabs.addTab(tab, "ABOUT")

    # ------------------------------------------------------------------
    # Engine Control Handlers
    # ------------------------------------------------------------------

    def start_analysis(self) -> None:
        """Start the real-time detection and overlay engine."""
        if self.engine.is_active():
            return
        if not self.engine.start_engine():
            return

        self.app_state_val.setText("● RUNNING")
        self.app_state_val.setStyleSheet("font-size: 16px; font-weight: bold; color: #10b981;")
        self.det_state_val.setText("Detection Engine: Active Tracking")

        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.resume_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

        if self.overlay:
            self.overlay.show()
            self.overlay.set_paused(False)

    def pause_analysis(self) -> None:
        """Temporarily pause detection loop."""
        if not self.engine.is_active():
            return
        self.engine.pause_engine()
        self.app_state_val.setText("● PAUSED")
        self.app_state_val.setStyleSheet("font-size: 16px; font-weight: bold; color: #f59e0b;")
        self.pause_btn.setEnabled(False)
        self.resume_btn.setEnabled(True)
        if self.overlay:
            self.overlay.set_paused(True)

    def resume_analysis(self) -> None:
        """Resume paused detection loop."""
        if not self.engine.is_active():
            return
        self.engine.resume_engine()
        self.app_state_val.setText("● RUNNING")
        self.app_state_val.setStyleSheet("font-size: 16px; font-weight: bold; color: #10b981;")
        self.pause_btn.setEnabled(True)
        self.resume_btn.setEnabled(False)
        if self.overlay:
            self.overlay.set_paused(False)

    def stop_analysis(self) -> None:
        """Halt detection engine cleanly."""
        self.engine.stop_engine()
        self.app_state_val.setText("● STOPPED")
        self.app_state_val.setStyleSheet("font-size: 16px; font-weight: bold; color: #ef4444;")
        self.det_state_val.setText("Detection Engine: Idle")

        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)

        if self.overlay:
            self.overlay.update_tracks([], {})
            self.overlay.set_paused(False)

    def toggle_hud(self) -> None:
        """Toggle HUD overlay visibility."""
        if self.overlay:
            self.overlay.toggle_hud_visibility()
            vis = self.overlay._visible_hud
            self.toggle_hud_btn.setText("Hide HUD (F8)" if vis else "Show HUD (F8)")

    # ------------------------------------------------------------------
    # Telemetry & Signal Slots
    # ------------------------------------------------------------------

    @pyqtSlot(list, dict)
    def _on_detections_ready(self, detections: list, attrs: dict) -> None:
        """Update live table and summary analytics."""
        self.table.setRowCount(len(detections))
        confs: List[float] = []
        move_counts: Dict[str, int] = {}
        color_counts: Dict[str, int] = {}

        for row, det in enumerate(detections):
            t_id = det.get("track_id", 0)
            attr = attrs.get(t_id, {})
            conf = float(det.get("confidence", 0.0))
            confs.append(conf)

            mv = str(attr.get("movement", "UNKNOWN"))
            move_counts[mv] = move_counts.get(mv, 0) + 1
            up_col = str(attr.get("upper_color", "N/A"))
            if up_col not in ("N/A", "Analyzing...", "Unknown", "Naməlum"):
                color_counts[up_col] = color_counts.get(up_col, 0) + 1

            self.table.setItem(row, 0, QTableWidgetItem(det.get("display_id", f"#{t_id:03d}")))
            self.table.setItem(row, 1, QTableWidgetItem(f"{conf:.1%}"))
            self.table.setItem(row, 2, QTableWidgetItem(str(attr.get("posture", "UNKNOWN"))))
            self.table.setItem(row, 3, QTableWidgetItem(str(attr.get("action", "NONE"))))
            self.table.setItem(row, 4, QTableWidgetItem(str(attr.get("held_item") or "-")))
            self.table.setItem(row, 5, QTableWidgetItem(up_col))
            self.table.setItem(row, 6, QTableWidgetItem(str(attr.get("lower_color", "N/A"))))
            self.table.setItem(row, 7, QTableWidgetItem(str(attr.get("face_status", "UNCERTAIN"))))
            self.table.setItem(row, 8, QTableWidgetItem(mv))
            self.table.setItem(row, 9, QTableWidgetItem(str(attr.get("dwell_str", "00:00"))))

        sess = self.tracker.get_session_stats()
        mean_conf = (sum(confs) / len(confs)) if confs else 0.0
        self.an_active_lbl.setText(f"Active Tracks: {len(detections)}")
        self.an_total_lbl.setText(f"Total Session Detections: {sess.get('total_tracked', 0)}")
        self.an_conf_lbl.setText(f"Mean Confidence: {mean_conf:.1%}")
        self.an_last_lbl.setText(f"Last Update: {datetime.now().strftime('%H:%M:%S')}")
        mv_txt = ", ".join(f"{k}: {v}" for k, v in move_counts.items()) or "None"
        col_txt = ", ".join(f"{k}: {v}" for k, v in color_counts.items()) or "None"
        self.an_movement_lbl.setText(f"Movement Distribution: {mv_txt}")
        self.an_colors_lbl.setText(f"Dominant Clothing Colors: {col_txt}")

    @pyqtSlot(dict)
    def _on_tactical_ready(self, payload: dict) -> None:
        """Push full tactical layers (skeleton, objects, proximity, zone, cursor AI) to overlay & log."""
        if self.overlay and self.overlay.isVisible():
            self.overlay.update_tracks(
                payload.get("detections", []),
                payload.get("attrs", {}),
                objects_data=payload.get("objects"),
                proximity_pairs=payload.get("proximity_pairs"),
                zone_breached=bool(payload.get("zone_breached", False)),
                cursor_info=payload.get("cursor_info"),
            )
        for ev in payload.get("events", []):
            self.event_log.insertItem(0, ev)
            if self.event_log.count() > 100:
                self.event_log.takeItem(self.event_log.count() - 1)

    @pyqtSlot(dict)
    def _on_stats_ready(self, stats: dict) -> None:
        """Update metrics in dashboard."""
        cap_fps = stats.get("capture_fps", 0.0)
        det_fps = stats.get("detection_fps", 0.0)
        tracks_count = stats.get("active_tracks_count", 0)
        latency = stats.get("avg_latency_ms", 0.0)

        self.cap_fps_lbl.setText(f"{cap_fps:.1f} FPS")
        self.det_fps_lbl.setText(f"{det_fps:.1f} FPS")
        self.tracks_count_lbl.setText(f"{tracks_count} {'person' if tracks_count == 1 else 'persons'}")
        self.latency_lbl.setText(f"{latency:.1f} ms")

        # Session Overview
        tot = stats.get("total_detected_session", 0)
        dur = stats.get("session_duration_sec", 0.0)
        mins, secs = divmod(int(dur), 60)
        hrs, mins = divmod(mins, 60)
        self.sess_total_lbl.setText(f"Total Detected: <b>{tot}</b>")
        self.sess_duration_lbl.setText(f"Session Duration: <b>{hrs:02d}:{mins:02d}:{secs:02d}</b>")

        if self.overlay:
            self.overlay.update_session_stats({
                "fps": det_fps,
                "tracks": tracks_count,
                "duration": f"{mins:02d}:{secs:02d}",
            })

    @pyqtSlot(str, dict)
    def _on_guard_status_changed(self, status: str, info: dict) -> None:
        """Handle game / anti-cheat status alerts."""
        if status == GuardStatus.SAFE:
            self.guard_badge.setText("GUARD: SAFE")
            self.guard_badge.setStyleSheet(
                "background-color: #064e3b; color: #34d399; font-weight: bold; "
                "padding: 6px 14px; border-radius: 6px; border: 1px solid #059669;"
            )
            self.guard_info_lbl.setText("<b>Status:</b> ACTIVE MONITORING — System Safe")
            if self.overlay:
                self.overlay.set_guard_status("SAFE")
        else:
            proc = info.get("process_name", "Protected Game")
            self.guard_badge.setText("GAME DETECTED")
            self.guard_badge.setStyleSheet(
                "background-color: #7f1d1d; color: #fecaca; font-weight: bold; "
                "padding: 6px 14px; border-radius: 6px; border: 1px solid #ef4444;"
            )
            msg = f"{status} ({proc}) — ANALYTICS TEMPORARILY DISABLED"
            self.guard_info_lbl.setText(f"<b style='color:#ef4444;'>GAME DETECTED — ANALYTICS PAUSED ({proc})</b>")
            if self.overlay:
                self.overlay.update_tracks([], {})
                self.overlay.set_guard_status(status, msg)

    @pyqtSlot(str)
    def _on_error(self, message: str) -> None:
        """Display non-crashing friendly error message."""
        logger.error("Engine notification: %s", message)
        QMessageBox.warning(self, "Vision HUD Notification", message)

    def _refresh_system_telemetry(self) -> None:
        """Fetch real system load from SystemMonitor and refresh Diagnostics."""
        stats = self.sysmon.get_stats()
        if stats:
            self.cpu_bar.setValue(int(stats.cpu_percent))
            self.cpu_bar.setFormat(f"CPU: {stats.cpu_percent:.1f}%")

            self.ram_bar.setValue(int(stats.ram_percent))
            self.ram_bar.setFormat(f"RAM: {stats.ram_percent:.1f}% ({stats.ram_used_mb:.0f} MB / {stats.ram_total_mb:.0f} MB)")

            if stats.gpu_available and stats.gpu_name != "GPU DATA UNAVAILABLE":
                vram_str = f" | VRAM: {stats.gpu_memory_used_mb:.0f} MB" if stats.gpu_memory_used_mb is not None else ""
                self.gpu_lbl.setText(f"{stats.gpu_name}{vram_str}")
                self.device_lbl.setText("CUDA (GPU)")
                self.diag_gpu_lbl.setText(f"{stats.gpu_name}{vram_str}")
            else:
                self.gpu_lbl.setText("GPU DATA UNAVAILABLE")
                self.device_lbl.setText("CPU Multi-Thread")
                self.diag_gpu_lbl.setText("GPU DATA UNAVAILABLE (CPU Mode)")

        # Update Diagnostics tab
        cap_st = self.capture.get_status()
        self.diag_capture_lbl.setText(
            f"{'Running' if cap_st.get('running') else 'Idle'} | "
            f"Monitor: {cap_st.get('monitor')} | FPS: {cap_st.get('fps')} | "
            f"Exclusion: {'Active' if cap_st.get('exclusion_active') else 'Fallback'}"
        )
        m_info = self.detector.get_model_info()
        self.diag_model_lbl.setText(
            f"{m_info.get('model')} | Loaded: {m_info.get('loaded')} | "
            f"Device: {str(m_info.get('device')).upper()} | FP16: {m_info.get('fp16')}"
        )
        t_stats = self.tracker.get_session_stats()
        self.diag_tracker_lbl.setText(
            f"{t_stats.get('currently_active', 0)} active / {t_stats.get('total_tracked', 0)} total this session"
        )
        if self.overlay:
            self.diag_overlay_lbl.setText(
                f"Visible: {self.overlay._visible_hud} | Theme: {self.config_manager.get('theme', 'Tactical')}"
            )
        g_info = self.guard.get_detected_info()
        self.diag_guard_lbl.setText(
            f"Status: {g_info.get('status')} | Process: {g_info.get('process_name') or 'None'}"
        )

    def _on_profile_changed(self, profile_name: str) -> None:
        """Populate UI fields when user selects a performance profile preset."""
        prof = PERFORMANCE_PROFILES.get(profile_name)
        if not prof or profile_name == "CUSTOM":
            return
        self.set_fps_spin.setValue(int(prof.get("capture_fps", 30)))
        self.set_det_fps_spin.setValue(int(prof.get("detection_fps", 15)))
        isz = int(prof.get("input_size", 640))
        idx = self.set_input_size_combo.findData(isz)
        if idx >= 0:
            self.set_input_size_combo.setCurrentIndex(idx)
        self.set_fp16_chk.setChecked(bool(prof.get("fp16", False)))

    # ------------------------------------------------------------------
    # Settings & Configuration Management
    # ------------------------------------------------------------------

    def _browse_video_file(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "", "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*.*)"
        )
        if fp:
            self.set_video_edit.setText(fp)

    def _save_settings(self) -> None:
        """Save settings and apply them to running components in real time."""
        old_model = str(self.config_manager.get("model", DEFAULT_MODEL))
        new_model = self.set_model_combo.currentText()
        new_profile = self.set_profile_combo.currentText()
        new_conf = self.set_conf_spin.value()
        new_iou = self.set_iou_spin.value()
        new_det_fps = self.set_det_fps_spin.value()
        new_input_size = int(self.set_input_size_combo.currentData() or 640)
        new_device = self.set_device_combo.currentText()
        new_fp16 = self.set_fp16_chk.isChecked()
        new_adaptive = self.set_adaptive_chk.isChecked()
        new_src = str(self.set_source_combo.currentData() or "screen")
        new_cam = self.set_cam_spin.value()
        new_vid = self.set_video_edit.text().strip()
        new_mon = self.set_mon_combo.currentData()
        new_fps = self.set_fps_spin.value()

        new_roi = (
            [self.set_roi_x.value(), self.set_roi_y.value(),
             self.set_roi_w.value(), self.set_roi_h.value()]
            if self.set_roi_chk.isChecked() else None
        )
        new_zone = [
            self.set_zx1.value(), self.set_zy1.value(),
            self.set_zx2.value(), self.set_zy2.value(),
        ]

        new_theme = self.set_theme_combo.currentText()
        new_scale = self.set_scale_spin.value()
        new_opacity = self.set_opacity_spin.value()
        new_thickness = self.set_thickness_spin.value()
        new_corner = self.set_corner_spin.value()
        new_panel_w = self.set_panel_w_spin.value()
        new_font = self.set_font_spin.value()
        new_anim = self.set_anim_spin.value()
        new_lang = self.set_lang_combo.currentData()

        self.config_manager.set("model", new_model)
        self.config_manager.set("performance_profile", new_profile)
        self.config_manager.set("confidence", new_conf)
        self.config_manager.set("iou", new_iou)
        self.config_manager.set("detection_fps", new_det_fps)
        self.config_manager.set("input_size", new_input_size)
        self.config_manager.set("device", new_device)
        self.config_manager.set("fp16", new_fp16)
        self.config_manager.set("adaptive_performance", new_adaptive)
        self.config_manager.set("source_type", new_src)
        self.config_manager.set("webcam_index", new_cam)
        self.config_manager.set("video_path", new_vid)
        self.config_manager.set("monitor", new_mon)
        self.config_manager.set("capture_fps", new_fps)
        self.config_manager.set("capture_region", new_roi)
        self.config_manager.set("object_detection_enabled", self.set_obj_det_chk.isChecked())
        self.config_manager.set("cursor_inspect_enabled", self.set_cursor_chk.isChecked())
        self.config_manager.set("offline_vlm_enabled", self.set_vlm_chk.isChecked())
        self.config_manager.set("offline_vlm_model", self.set_vlm_model_edit.text().strip() or "llava")
        self.config_manager.set("show_skeleton", self.set_skel_chk.isChecked())
        self.config_manager.set("show_reticle", self.set_reticle_chk.isChecked())
        self.config_manager.set("show_velocity_vector", self.set_vel_chk.isChecked())
        self.config_manager.set("show_proximity_lines", self.set_prox_chk.isChecked())
        self.config_manager.set("show_dwell_time", self.set_dwell_chk.isChecked())
        self.config_manager.set("audio_alerts", self.set_audio_chk.isChecked())
        self.config_manager.set("zone_enabled", self.set_zone_chk.isChecked())
        self.config_manager.set("zone_rect", new_zone)
        self.config_manager.set("theme", new_theme)
        self.config_manager.set("hud_scale", new_scale)
        self.config_manager.set("hud_opacity", new_opacity)
        self.config_manager.set("box_thickness", new_thickness)
        self.config_manager.set("corner_length", new_corner)
        self.config_manager.set("panel_width", new_panel_w)
        self.config_manager.set("font_size", new_font)
        self.config_manager.set("animation_speed", new_anim)
        self.config_manager.set("language", new_lang)
        self.config_manager.set("show_labels", self.set_show_labels.isChecked())
        self.config_manager.set("show_panel", self.set_show_panel.isChecked())
        self.config_manager.set("show_confidence", self.set_show_conf.isChecked())
        self.config_manager.set("show_trails", self.set_show_trails.isChecked())
        self.config_manager.save()

        # Apply to live components
        self.detector.set_confidence(new_conf)
        self.detector.set_iou(new_iou)
        self.detector.set_detection_fps(new_det_fps)
        self.detector.set_input_size(new_input_size)
        self.detector.set_device(new_device, new_fp16)
        self.detector.set_object_detection(self.set_obj_det_chk.isChecked())
        if new_model != old_model and self.detector.get_model_info().get("loaded"):
            if not self.detector.reload_model(new_model):
                QMessageBox.warning(self, "Model Load Warning", f"Could not load {new_model}.")

        self.capture.set_fps(new_fps)
        self.capture.set_source(new_src, new_cam, new_vid)
        if new_mon is not None:
            self.capture.set_monitor(new_mon)
            src_label = (
                f"Webcam #{new_cam}" if new_src == "webcam"
                else (f"Video: {pathlib.Path(new_vid).name}" if new_src == "video"
                      else ("All Monitors" if new_mon == -1 else f"Monitor {int(new_mon) + 1}"))
            )
            self.cap_source_val.setText(f"Capture Source: {src_label}")
        self.capture.set_region(tuple(new_roi) if new_roi else None)
        self.attributes.set_language(new_lang)
        if self.inspector:
            self.inspector.configure(
                self.set_cursor_chk.isChecked(),
                self.set_vlm_chk.isChecked(),
                self.set_vlm_model_edit.text().strip() or "llava",
            )

        if self.overlay:
            self.overlay.update_config(build_hud_config(self.config_manager))

        self.model_lbl.setText(new_model)
        QMessageBox.information(self, "Settings Saved", "Configuration successfully saved and applied in real time.")

    def _reset_settings(self) -> None:
        """Reset config to factory defaults."""
        self.config_manager.reset_to_defaults()
        self.config_manager.save()
        QMessageBox.information(self, "Settings Reset", "Settings have been reset to defaults.")

    def _refresh_protected_process_list(self) -> None:
        self.proc_list.clear()
        for p in self.config_manager.get_protected_processes():
            self.proc_list.addItem(p)

    def _add_protected_process(self) -> None:
        p_name = self.new_proc_input.text().strip().lower()
        if p_name:
            if not p_name.endswith(".exe"):
                p_name += ".exe"
            self.config_manager.add_protected_process(p_name)
            self.guard.add_protected_process(p_name)
            self.config_manager.save()
            self.new_proc_input.clear()
            self._refresh_protected_process_list()

    def _remove_protected_process(self) -> None:
        item = self.proc_list.currentItem()
        if item:
            name = item.text()
            self.config_manager.remove_protected_process(name)
            self.guard.remove_protected_process(name)
            self.config_manager.save()
            self._refresh_protected_process_list()

    def _clear_session_tracks(self) -> None:
        self.tracker.clear_session()
        self.table.setRowCount(0)
        if self.overlay:
            self.overlay.update_tracks([], {})

    def _export_session_data(self) -> None:
        """Export anonymized session metrics to CSV (no personal image data)."""
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Export Session Analytics CSV", "vision_hud_session.csv", "CSV Files (*.csv)"
        )
        if filepath:
            stats = self.tracker.get_session_stats()
            success = utils.export_session_stats(stats, filepath)
            if success:
                QMessageBox.information(self, "Export Complete", f"Session metrics exported to:\n{filepath}")
            else:
                QMessageBox.warning(self, "Export Failed", "Could not export session statistics.")

    def _open_wizard(self) -> None:
        w = SetupWizard(self.config_manager, self)
        if w.exec_() == QDialog.Accepted:
            self._refresh_from_config()

    def _refresh_from_config(self) -> None:
        """Reload widgets from config manager."""
        self.model_lbl.setText(str(self.config_manager.get("model", "yolov8n.pt")))
        self.set_model_combo.setCurrentText(str(self.config_manager.get("model", "yolov8n.pt")))
        self.set_conf_spin.setValue(float(self.config_manager.get("confidence", 0.45)))
        self.set_theme_combo.setCurrentText(str(self.config_manager.get("theme", "Tactical")))

    # ------------------------------------------------------------------
    # Keyboard Shortcuts & System Tray
    # ------------------------------------------------------------------

    def _setup_shortcuts(self) -> None:
        """Register both local QShortcuts and system-wide Windows Global Hotkeys."""
        sc_f8 = QShortcut(QKeySequence(Qt.Key_F8), self)
        sc_f8.activated.connect(self.toggle_hud)

        sc_f9 = QShortcut(QKeySequence(Qt.Key_F9), self)
        sc_f9.activated.connect(self.safe_exit)

        sc_f10 = QShortcut(QKeySequence(Qt.Key_F10), self)
        sc_f10.activated.connect(self._toggle_pause_resume)

        sc_f11 = QShortcut(QKeySequence(Qt.Key_F11), self)
        sc_f11.activated.connect(self._cycle_hud_theme)

        sc_show = QShortcut(QKeySequence("Ctrl+Shift+H"), self)
        sc_show.activated.connect(self.show_dashboard)

        sc_pause = QShortcut(QKeySequence("Ctrl+Shift+P"), self)
        sc_pause.activated.connect(self.pause_analysis)

        self.hotkey_filter = GlobalHotkeyManager({
            1: self.toggle_hud,
            2: self.safe_exit,
            3: self._toggle_pause_resume,
            4: self._cycle_hud_theme,
            5: self.show_dashboard,
            6: self.pause_analysis,
        })
        app = QApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self.hotkey_filter)
        conflicts = self.hotkey_filter.register_all()
        if conflicts:
            QTimer.singleShot(
                600,
                lambda: QMessageBox.warning(
                    self,
                    "Global Hotkey Conflict",
                    "Some global hotkeys are already in use by another application:\n"
                    + "\n".join(f"• {c}" for c in conflicts)
                    + "\n\nThey will still work while Vision HUD is focused.",
                ),
            )

    def _toggle_pause_resume(self) -> None:
        if self.engine.is_paused():
            self.resume_analysis()
        else:
            self.pause_analysis()

    def _cycle_hud_theme(self) -> None:
        themes = list(HUD_THEMES.keys())
        current = self.config_manager.get("theme", "Tactical")
        idx = (themes.index(current) + 1) % len(themes) if current in themes else 0
        new_theme = themes[idx]
        self.config_manager.set("theme", new_theme)
        self.set_theme_combo.setCurrentText(new_theme)
        self._save_settings()

    def show_dashboard(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()

    def safe_exit(self) -> None:
        """Safely shut down all background threads, global hotkeys, and close."""
        if hasattr(self, "hotkey_filter") and self.hotkey_filter:
            self.hotkey_filter.unregister_all()
        self.stop_analysis()
        if self.overlay:
            self.overlay.close()
        self.close()

    def _setup_tray_icon(self) -> None:
        """Create a system tray icon for background access."""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray = QSystemTrayIcon(self)
        # Create a simple colored pixmap for icon
        pix = QPixmap(16, 16)
        pix.fill(QColor(0, 212, 255))
        self.tray.setIcon(QIcon(pix))
        self.tray.setToolTip(APP_NAME)

        menu = QMenu(self)
        a_show = QAction("Open Control Panel", self)
        a_show.triggered.connect(self.show_dashboard)
        a_toggle = QAction("Toggle HUD (F8)", self)
        a_toggle.triggered.connect(self.toggle_hud)
        a_exit = QAction("Exit Vision HUD (F9)", self)
        a_exit.triggered.connect(self.safe_exit)

        menu.addAction(a_show)
        menu.addAction(a_toggle)
        menu.addSeparator()
        menu.addAction(a_exit)
        self.tray.setContextMenu(menu)
        self.tray.show()

    def closeEvent(self, event) -> None:
        """Ensure clean shutdown when window is closed."""
        if hasattr(self, "hotkey_filter") and self.hotkey_filter:
            self.hotkey_filter.unregister_all()
        self.stop_analysis()
        if self.overlay:
            self.overlay.close()
        event.accept()


# ---------------------------------------------------------------------------
# Global Application Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    """Main execution function."""
    app_dir = utils.get_app_dir()
    logs_dir = str(app_dir / "logs")
    logger_root = utils.setup_logging(logs_dir)
    logger_root.info("==================================================")
    logger_root.info("Starting %s v%s", APP_NAME, APP_VERSION)
    logger_root.info("==================================================")

    # 1. Initialize Configuration
    config_dir = str(app_dir / "config")
    config_mgr = ConfigManager(config_dir=config_dir)

    # 2. Check GUI framework
    if not _HAS_PYQT5:
        print(
            "ERROR: PyQt5 is required for VISION HUD.\n"
            "Please install it using: pip install PyQt5\n"
            "Or run the automated installer: .\\install.ps1"
        )
        return 1

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyleSheet(APP_STYLESHEET)

    # 3. Notify if config was corrupted and recovered
    if getattr(config_mgr, "corrupt_loaded", False):
        QMessageBox.warning(
            None,
            "Configuration Recovered",
            "settings.json was corrupted or unreadable.\n"
            "Vision HUD loaded default settings and backed up the old file.",
        )

    # First run check -> Launch SetupWizard
    is_first_run = not config_mgr.get("first_run_completed", False)
    if is_first_run:
        wizard = SetupWizard(config_mgr)
        wizard.exec_()

    # 4. Initialize Core Components
    mon_idx = int(config_mgr.get("monitor", DEFAULT_MONITOR))
    target_cap_fps = int(config_mgr.get("capture_fps", DEFAULT_CAPTURE_FPS))
    roi_cfg = config_mgr.get("capture_region", None)
    roi_tuple = tuple(roi_cfg) if (isinstance(roi_cfg, (list, tuple)) and len(roi_cfg) == 4) else None
    capture = ScreenCapture(
        monitor_index=mon_idx,
        target_fps=target_cap_fps,
        region=roi_tuple,
        source_type=str(config_mgr.get("source_type", "screen")),
        webcam_index=int(config_mgr.get("webcam_index", 0)),
        video_path=str(config_mgr.get("video_path", "")),
    )

    model_name = str(config_mgr.get("model", DEFAULT_MODEL))
    obj_model_name = str(config_mgr.get("object_model", DEFAULT_OBJECT_MODEL))
    conf_val = float(config_mgr.get("confidence", DEFAULT_CONFIDENCE))
    iou_val = float(config_mgr.get("iou", DEFAULT_IOU))
    det_fps = int(config_mgr.get("detection_fps", DEFAULT_DETECTION_FPS))
    input_size = int(config_mgr.get("input_size", 640))
    device_pref = str(config_mgr.get("device", "auto"))
    use_fp16 = bool(config_mgr.get("fp16", False))
    detector = HumanDetector(
        model_path=model_name,
        object_model_path=obj_model_name,
        confidence=conf_val,
        iou_threshold=iou_val,
        detection_fps=det_fps,
        input_size=input_size,
        device=device_pref,
        use_fp16=use_fp16,
        object_detection_enabled=bool(config_mgr.get("object_detection_enabled", True)),
    )

    tracker = TrackManager(max_lost_frames=int(config_mgr.get("track_buffer", 30)))
    analyzer = AttributeAnalyzer(
        update_interval_frames=15,
        language=str(config_mgr.get("language", "en")),
    )
    inspector = OfflineInspector(
        enabled=bool(config_mgr.get("cursor_inspect_enabled", True)),
        vlm_enabled=bool(config_mgr.get("offline_vlm_enabled", False)),
        vlm_model=str(config_mgr.get("offline_vlm_model", "llava")),
    )
    sysmon = SystemMonitor(update_interval=1.0)

    protected = config_mgr.get_protected_processes()
    guard = WindowGuard(protected_processes=protected, check_interval=0.5)

    # 5. Build Transparent HUD Overlay
    hud_cfg = build_hud_config(config_mgr)

    overlay = None
    try:
        overlay = create_overlay(screen_index=mon_idx, config=hud_cfg)
        if hasattr(overlay, "winId") and overlay.winId():
            capture.set_overlay_hwnd(int(overlay.winId()))
    except Exception as exc:
        logger_root.warning("Could not instantiate HUD overlay: %s", exc)

    # 6. Instantiate and Display Main Window
    main_win = MainWindow(
        config_manager=config_mgr,
        capture=capture,
        detector=detector,
        tracker=tracker,
        attributes=analyzer,
        sysmon=sysmon,
        guard=guard,
        inspector=inspector,
        overlay=overlay,
    )
    main_win.show()

    logger_root.info("Main dashboard window opened successfully.")
    exit_code = app.exec_()
    logger_root.info("Application exited with code %d", exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
