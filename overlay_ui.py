"""
overlay_ui.py — Transparent Tactical HUD Overlay for VISION HUD.

Renders a frameless, always-on-top, mouse-transparent PyQt5 HUD featuring:
- Tactical corner boxes & target-lock reticles (supports Crimson Red & 6 other themes)
- 17-point COCO pose skeleton & glowing joint markers
- Velocity vector arrows & short-term movement trails
- Smart anti-overlap info panels (AZ/EN) with posture, gesture, gaze, held item & dwell time
- Crowd proximity connectors & virtual restricted zone alerts
- Offline AI Cursor Inspector floating scanner card
- Game Guard pause banner
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from threading import Lock
from typing import Optional

from PyQt5.QtCore import QPoint, QRect, QTimer, Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QLinearGradient, QPaintEvent, QPainter, QPen
from PyQt5.QtWidgets import QApplication, QWidget

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default theme colors (RGBA)
# ---------------------------------------------------------------------------
COLOR_CYAN = (0, 255, 255, 220)
COLOR_CRIMSON = (255, 45, 65, 235)
COLOR_ELECTRIC_BLUE = (30, 144, 255, 220)
COLOR_AMBER = (255, 191, 0, 210)
COLOR_GRAY = (160, 160, 160, 180)
COLOR_WHITE = (255, 255, 255, 225)
COLOR_BLACK_PANEL = (12, 10, 16, 190)
COLOR_GREEN = (0, 255, 110, 210)

_LERP_FACTOR: float = 0.28

# COCO 17-point skeleton bone connections
_SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Arms
    (5, 11), (6, 12), (11, 12),              # Torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
]

_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "TRACK_ID": "TRACK ID",
        "POSTURE": "POSTURE",
        "ACTION": "ACTION",
        "HEAD_GAZE": "GAZE",
        "HELD_ITEM": "HELD ITEM",
        "FACE_STATUS": "FACE",
        "UPPER_COLOR": "UPPER",
        "LOWER_COLOR": "LOWER",
        "MOVEMENT": "MOVEMENT",
        "SCREEN_SCALE": "SCALE",
        "DWELL": "DWELL",
        "CONFIDENCE": "CONF",
        "TRACK_STATUS": "STATUS",
        "PAUSED": "— ANALYTICS PAUSED —",
        "FPS": "FPS",
        "TRACKS": "TRACKS",
        "SESSION": "SESSION",
    },
    "az": {
        "TRACK_ID": "İZ İD",
        "POSTURE": "DURUŞ",
        "ACTION": "HƏRƏKƏT/JEST",
        "HEAD_GAZE": "BAXIŞ",
        "HELD_ITEM": "ƏLDƏKİ ƏŞYA",
        "FACE_STATUS": "ÜZ",
        "UPPER_COLOR": "ÜST RƏNG",
        "LOWER_COLOR": "ALT RƏNG",
        "MOVEMENT": "HƏRƏKƏT",
        "SCREEN_SCALE": "ÖLÇÜ",
        "DWELL": "MÜDDƏT",
        "CONFIDENCE": "ETİBAR",
        "TRACK_STATUS": "STATUS",
        "PAUSED": "— ANALİZ DAYANDIRILDI —",
        "FPS": "FPS",
        "TRACKS": "İZLƏR",
        "SESSION": "SESSİYA",
    },
}


def _label(key: str, language: str) -> str:
    return _LABELS.get(language, _LABELS["en"]).get(key, key)


@dataclasses.dataclass
class HUDConfig:
    """Central configuration for the HUD overlay appearance and tactical layers."""
    scale: float = 1.0
    box_thickness: int = 2
    panel_opacity: float = 0.88
    panel_width: int = 235
    font_size: int = 11
    corner_length: int = 20
    animation_speed: float = 1.0
    box_color: tuple = COLOR_CRIMSON
    text_color: tuple = COLOR_WHITE
    panel_color: tuple = COLOR_BLACK_PANEL
    accent_color: tuple = (255, 90, 60, 230)
    skeleton_color: tuple = (255, 60, 80, 215)
    show_labels: bool = True
    show_info_panel: bool = True
    show_confidence: bool = True
    show_trails: bool = True
    show_skeleton: bool = True
    show_reticle: bool = True
    show_velocity_vector: bool = True
    show_proximity_lines: bool = True
    show_dwell_time: bool = True
    zone_enabled: bool = False
    zone_rect: tuple = (200, 180, 620, 560)
    language: str = "en"


@dataclasses.dataclass
class TrackVisual:
    track_id: int
    bbox: tuple
    confidence: float
    display_id: str
    alpha: float = 0.0
    smooth_x1: float = 0.0
    smooth_y1: float = 0.0
    smooth_x2: float = 0.0
    smooth_y2: float = 0.0
    trail: list = dataclasses.field(default_factory=list)
    keypoints: Optional[list] = None
    attribute_data: Optional[dict] = None


class HUDOverlay(QWidget):
    """Full-screen transparent PyQt5 HUD overlay."""

    def __init__(
        self,
        screen_geometry: QRect,
        config: HUDConfig,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setGeometry(screen_geometry)

        self._config: HUDConfig = config
        self._tracks: dict[int, TrackVisual] = {}
        self._objects: list[dict] = []
        self._proximity_pairs: list[tuple[int, int, float]] = []
        self._zone_breached: bool = False
        self._cursor_info: Optional[dict] = None
        self._guard_status: str = "SAFE"
        self._guard_message: str = ""
        self._lock: Lock = Lock()
        self._paused: bool = False
        self._visible_hud: bool = True
        self._screen_geometry: QRect = screen_geometry
        self._session_stats: dict = {}

        self._animation_timer = QTimer(self)
        self._animation_timer.setInterval(16)
        self._animation_timer.timeout.connect(self._animate)
        self._animation_timer.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def update_tracks(
        self,
        detections_data: list[dict],
        attributes_data: dict[int, dict],
        objects_data: Optional[list[dict]] = None,
        proximity_pairs: Optional[list[tuple[int, int, float]]] = None,
        zone_breached: bool = False,
        cursor_info: Optional[dict] = None,
    ) -> None:
        incoming_ids: set[int] = set()
        with self._lock:
            for det in detections_data:
                tid = int(det["track_id"])
                incoming_ids.add(tid)
                bbox = (
                    float(det["x1"]),
                    float(det["y1"]),
                    float(det["x2"]),
                    float(det["y2"]),
                )
                if tid in self._tracks:
                    visual = self._tracks[tid]
                    visual.bbox = bbox
                    visual.confidence = float(det.get("confidence", visual.confidence))
                    visual.display_id = str(det.get("display_id", visual.display_id))
                    visual.attribute_data = attributes_data.get(tid)
                    visual.keypoints = det.get("keypoints")
                    if "trail" in det:
                        visual.trail = list(det["trail"])
                else:
                    cx = (bbox[0] + bbox[2]) / 2
                    cy = (bbox[1] + bbox[3]) / 2
                    visual = TrackVisual(
                        track_id=tid,
                        bbox=bbox,
                        confidence=float(det.get("confidence", 0.0)),
                        display_id=str(det.get("display_id", f"PERSON #{tid:03d}")),
                        alpha=0.0,
                        smooth_x1=cx,
                        smooth_y1=cy,
                        smooth_x2=cx,
                        smooth_y2=cy,
                        trail=list(det.get("trail", [])),
                        keypoints=det.get("keypoints"),
                        attribute_data=attributes_data.get(tid),
                    )
                    self._tracks[tid] = visual

            for tid in set(self._tracks.keys()) - incoming_ids:
                del self._tracks[tid]

            self._objects = list(objects_data or [])
            self._proximity_pairs = list(proximity_pairs or [])
            self._zone_breached = bool(zone_breached)
            self._cursor_info = dict(cursor_info) if cursor_info else None

    def set_guard_status(self, status: str, message: str = "") -> None:
        with self._lock:
            self._guard_status = status
            self._guard_message = message
            if status != "SAFE":
                self._tracks.clear()
                self._objects.clear()
                self._proximity_pairs.clear()
                self._cursor_info = None
        self.update()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
        self.update()

    def update_session_stats(self, stats: dict) -> None:
        with self._lock:
            self._session_stats = dict(stats)
        self.update()

    def toggle_hud_visibility(self) -> None:
        with self._lock:
            self._visible_hud = not self._visible_hud
        self.update()

    def update_config(self, config: HUDConfig) -> None:
        with self._lock:
            self._config = config
        self.update()

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------
    def _animate(self) -> None:
        needs_repaint = False
        speed = max(0.05, self._config.animation_speed)
        alpha_step = 0.06 * speed

        with self._lock:
            has_reticle = self._config.show_reticle and len(self._tracks) > 0
            if has_reticle or self._guard_status != "SAFE" or self._cursor_info is not None:
                needs_repaint = True

            for visual in self._tracks.values():
                if visual.alpha < 1.0:
                    visual.alpha = min(1.0, visual.alpha + alpha_step)
                    needs_repaint = True

                tx1, ty1, tx2, ty2 = visual.bbox
                lerp = min(1.0, _LERP_FACTOR * speed)
                nx1 = visual.smooth_x1 + (tx1 - visual.smooth_x1) * lerp
                ny1 = visual.smooth_y1 + (ty1 - visual.smooth_y1) * lerp
                nx2 = visual.smooth_x2 + (tx2 - visual.smooth_x2) * lerp
                ny2 = visual.smooth_y2 + (ty2 - visual.smooth_y2) * lerp

                if (
                    abs(nx1 - visual.smooth_x1) > 0.1
                    or abs(ny1 - visual.smooth_y1) > 0.1
                    or abs(nx2 - visual.smooth_x2) > 0.1
                    or abs(ny2 - visual.smooth_y2) > 0.1
                ):
                    needs_repaint = True

                visual.smooth_x1 = nx1
                visual.smooth_y1 = ny1
                visual.smooth_x2 = nx2
                visual.smooth_y2 = ny2

        if needs_repaint:
            self.update()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        if not self._visible_hud:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)

        with self._lock:
            guard_status = self._guard_status
            paused = self._paused
            tracks_snapshot = list(self._tracks.values())
            tracks_by_id = dict(self._tracks)
            objects_snap = list(self._objects)
            prox_snap = list(self._proximity_pairs)
            zone_breached = self._zone_breached
            cursor_snap = dict(self._cursor_info) if self._cursor_info else None
            config = self._config

        if guard_status != "SAFE":
            self._draw_guard_warning(painter)
            self._draw_session_stats(painter)
            painter.end()
            return

        # 1. Virtual Restricted Zone
        if config.zone_enabled:
            self._draw_restricted_zone(painter, config, zone_breached)

        # 2. Crowd proximity connector lines
        if config.show_proximity_lines and prox_snap:
            self._draw_proximity_lines(painter, tracks_by_id, prox_snap)

        # 3. Secondary detected objects (phone, cup, laptop, car, etc.)
        for obj in objects_snap:
            self._draw_object_marker(painter, obj, config)

        # 4. Per-person tactical HUD
        occupied_panels: list[QRect] = []
        for visual in tracks_snapshot:
            if visual.alpha <= 0.0:
                continue
            if config.show_trails and len(visual.trail) >= 2:
                self._draw_movement_trail(painter, visual)
            if config.show_skeleton and visual.keypoints:
                self._draw_pose_skeleton(painter, visual, config)
            self._draw_corner_box(painter, visual)
            if config.show_reticle:
                self._draw_target_reticle(painter, visual, config)
            if config.show_velocity_vector:
                self._draw_velocity_vector(painter, visual, config)
            if config.show_labels:
                self._draw_compact_tag(painter, visual)
            if config.show_info_panel:
                px, py = self._calculate_panel_position(visual.bbox, occupied_panels)
                panel_rect = self._draw_info_panel(painter, visual, px, py)
                occupied_panels.append(panel_rect)
                smooth_rect = QRect(
                    int(visual.smooth_x1),
                    int(visual.smooth_y1),
                    int(visual.smooth_x2 - visual.smooth_x1),
                    int(visual.smooth_y2 - visual.smooth_y1),
                )
                self._draw_leader_line(painter, smooth_rect, panel_rect)

        # 5. Offline AI Cursor Inspector floating scanner
        if cursor_snap:
            self._draw_cursor_inspector(painter, cursor_snap, config)

        # 6. Top-left session stats & pause banner
        self._draw_session_stats(painter)
        if paused:
            self._draw_pause_indicator(painter)

        painter.end()

    # ------------------------------------------------------------------
    # Drawing Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _make_qcolor(rgba: tuple, alpha_override: Optional[float] = None) -> QColor:
        r, g, b, a = rgba
        if alpha_override is not None:
            a = int(max(0, min(255, a * alpha_override)))
        return QColor(int(r), int(g), int(b), int(a))

    def _box_rgba(self, visual: TrackVisual) -> tuple:
        attrs = visual.attribute_data or {}
        if attrs.get("posture") == "FALLEN":
            return (255, 30, 50, 250)
        if visual.confidence < 0.5:
            return COLOR_AMBER
        return self._config.box_color

    def _draw_corner_box(self, painter: QPainter, visual: TrackVisual) -> None:
        x1 = int(visual.smooth_x1)
        y1 = int(visual.smooth_y1)
        x2 = int(visual.smooth_x2)
        y2 = int(visual.smooth_y2)
        cl = self._config.corner_length
        thickness = self._config.box_thickness

        base_color = self._make_qcolor(self._box_rgba(visual), visual.alpha)
        glow_color = QColor(base_color)
        glow_color.setAlpha(int(base_color.alpha() * 0.28))

        corners = [
            [(QPoint(x1, y1 + cl), QPoint(x1, y1)), (QPoint(x1, y1), QPoint(x1 + cl, y1))],
            [(QPoint(x2 - cl, y1), QPoint(x2, y1)), (QPoint(x2, y1), QPoint(x2, y1 + cl))],
            [(QPoint(x1, y2 - cl), QPoint(x1, y2)), (QPoint(x1, y2), QPoint(x1 + cl, y2))],
            [(QPoint(x2 - cl, y2), QPoint(x2, y2)), (QPoint(x2, y2), QPoint(x2, y2 - cl))],
        ]

        painter.setPen(QPen(glow_color, thickness + 3, Qt.SolidLine, Qt.RoundCap))
        for corner in corners:
            for p1, p2 in corner:
                painter.drawLine(p1, p2)

        painter.setPen(QPen(base_color, thickness, Qt.SolidLine, Qt.RoundCap))
        for corner in corners:
            for p1, p2 in corner:
                painter.drawLine(p1, p2)

    def _draw_pose_skeleton(self, painter: QPainter, visual: TrackVisual, cfg: HUDConfig) -> None:
        kps = visual.keypoints
        if not kps or len(kps) < 17:
            return
        skel_col = self._make_qcolor(cfg.skeleton_color, visual.alpha)
        glow_col = QColor(skel_col)
        glow_col.setAlpha(int(skel_col.alpha() * 0.25))

        for i, j in _SKELETON_EDGES:
            x1, y1, c1 = kps[i]
            x2, y2, c2 = kps[j]
            if c1 < 0.35 or c2 < 0.35 or (x1 == 0 and y1 == 0) or (x2 == 0 and y2 == 0):
                continue
            p1, p2 = QPoint(int(x1), int(y1)), QPoint(int(x2), int(y2))
            painter.setPen(QPen(glow_col, 4, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(p1, p2)
            painter.setPen(QPen(skel_col, 2, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(p1, p2)

        joint_fill = self._make_qcolor(cfg.text_color, visual.alpha)
        painter.setBrush(QBrush(joint_fill))
        painter.setPen(QPen(skel_col, 1.5))
        for x, y, c in kps:
            if c >= 0.35 and (x > 0 or y > 0):
                painter.drawEllipse(QPoint(int(x), int(y)), 3, 3)
        painter.setBrush(Qt.NoBrush)

    def _draw_target_reticle(self, painter: QPainter, visual: TrackVisual, cfg: HUDConfig) -> None:
        x1, y1 = int(visual.smooth_x1), int(visual.smooth_y1)
        x2, y2 = int(visual.smooth_x2), int(visual.smooth_y2)
        if x2 - x1 < 20 or y2 - y1 < 20:
            return
        # Subtle animated horizontal scanline inside the target box
        phase = (time.monotonic() * 0.7 * max(0.2, cfg.animation_speed)) % 1.0
        scan_y = int(y1 + phase * (y2 - y1))
        col = self._make_qcolor(cfg.accent_color, visual.alpha * 0.38)
        painter.setPen(QPen(col, 1, Qt.DashLine))
        painter.drawLine(x1 + 4, scan_y, x2 - 4, scan_y)

        # Chest/center tactical crosshair
        cx, cy = (x1 + x2) // 2, int(y1 + (y2 - y1) * 0.35)
        r = 7
        ret_col = self._make_qcolor(cfg.box_color, visual.alpha * 0.65)
        painter.setPen(QPen(ret_col, 1))
        painter.drawEllipse(QPoint(cx, cy), r, r)
        painter.drawLine(cx - r - 3, cy, cx - 2, cy)
        painter.drawLine(cx + 2, cy, cx + r + 3, cy)
        painter.drawLine(cx, cy - r - 3, cx, cy - 2)
        painter.drawLine(cx, cy + 2, cx, cy + r + 3)

    def _draw_velocity_vector(self, painter: QPainter, visual: TrackVisual, cfg: HUDConfig) -> None:
        attrs = visual.attribute_data or {}
        vx = float(attrs.get("vx", 0.0))
        vy = float(attrs.get("vy", 0.0))
        speed = math.hypot(vx, vy)
        if speed < 8.0:
            return
        cx = int((visual.smooth_x1 + visual.smooth_x2) / 2)
        cy = int((visual.smooth_y1 + visual.smooth_y2) / 2)
        scale = min(65.0, max(16.0, speed * 0.45))
        ex = int(cx + (vx / speed) * scale)
        ey = int(cy + (vy / speed) * scale)
        col = self._make_qcolor(cfg.accent_color, visual.alpha * 0.9)
        painter.setPen(QPen(col, 2, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(QPoint(cx, cy), QPoint(ex, ey))
        painter.setBrush(QBrush(col))
        painter.drawEllipse(QPoint(ex, ey), 3, 3)
        painter.setBrush(Qt.NoBrush)

    def _draw_restricted_zone(self, painter: QPainter, cfg: HUDConfig, breached: bool) -> None:
        zx1, zy1, zx2, zy2 = (int(v) for v in cfg.zone_rect)
        rect = QRect(zx1, zy1, max(20, zx2 - zx1), max(20, zy2 - zy1))
        col = QColor(255, 40, 60, 220) if breached else QColor(255, 165, 0, 165)
        fill = QColor(255, 40, 60, 40) if breached else QColor(255, 165, 0, 16)
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(col, 2, Qt.DashLine))
        painter.drawRect(rect)
        painter.setFont(QFont("Consolas", 10, QFont.Bold))
        painter.setPen(QPen(col))
        lbl = "RESTRICTED ZONE — BREACH DETECTED" if breached else "RESTRICTED ZONE — ARMED"
        painter.drawText(zx1 + 8, max(18, zy1 - 6), lbl)
        painter.setBrush(Qt.NoBrush)

    def _draw_proximity_lines(
        self,
        painter: QPainter,
        tracks_by_id: dict[int, TrackVisual],
        pairs: list[tuple[int, int, float]],
    ) -> None:
        for id1, id2, dist in pairs:
            t1 = tracks_by_id.get(id1)
            t2 = tracks_by_id.get(id2)
            if not t1 or not t2:
                continue
            p1 = QPoint(int((t1.smooth_x1 + t1.smooth_x2) / 2), int((t1.smooth_y1 + t1.smooth_y2) / 2))
            p2 = QPoint(int((t2.smooth_x1 + t2.smooth_x2) / 2), int((t2.smooth_y1 + t2.smooth_y2) / 2))
            col = QColor(255, 120, 40, 190)
            painter.setPen(QPen(col, 1.5, Qt.DotLine))
            painter.drawLine(p1, p2)
            mid = QPoint((p1.x() + p2.x()) // 2, (p1.y() + p2.y()) // 2)
            painter.setFont(QFont("Consolas", 9, QFont.Bold))
            painter.drawText(mid.x() + 4, mid.y() - 4, f"PROX {int(dist)}px")

    def _draw_object_marker(self, painter: QPainter, obj: dict, cfg: HUDConfig) -> None:
        x1, y1, x2, y2 = int(obj["x1"]), int(obj["y1"]), int(obj["x2"]), int(obj["y2"])
        col = self._make_qcolor(cfg.accent_color, 0.85)
        painter.setPen(QPen(col, 1, Qt.DashLine))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRect(x1, y1, max(4, x2 - x1), max(4, y2 - y1)))
        tag = f"{obj['label']} {obj['confidence']*100:.0f}%"
        painter.setFont(QFont("Consolas", 9, QFont.Bold))
        painter.drawText(x1 + 2, max(12, y1 - 4), tag)

    def _draw_cursor_inspector(self, painter: QPainter, info: dict, cfg: HUDConfig) -> None:
        cx = int(info.get("cursor_x", 0))
        cy = int(info.get("cursor_y", 0))
        lbl = str(info.get("label", "Scanning..."))
        conf = float(info.get("confidence", 0.0))
        detail = str(info.get("detail", ""))
        engine = str(info.get("source_engine", "Offline AI"))

        sw = self._screen_geometry.width()
        sh = self._screen_geometry.height()
        box_w = 240
        box_h = 62 if not detail else 78
        px = min(sw - box_w - 8, cx + 18)
        py = min(sh - box_h - 8, cy + 18)

        # Target ring around cursor
        accent = self._make_qcolor(cfg.box_color, 0.85)
        painter.setPen(QPen(accent, 1.5))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPoint(cx, cy), 14, 14)

        panel_rect = QRect(px, py, box_w, box_h)
        painter.setBrush(QBrush(self._make_qcolor(cfg.panel_color, cfg.panel_opacity)))
        painter.setPen(QPen(accent, 1))
        painter.drawRoundedRect(panel_rect, 5, 5)

        painter.setFont(QFont("Consolas", 9, QFont.Bold))
        painter.setPen(QPen(accent))
        painter.drawText(px + 8, py + 15, f"AI CURSOR SCAN [{engine}]")

        painter.setFont(QFont("Consolas", 10, QFont.Bold))
        painter.setPen(QPen(self._make_qcolor(cfg.text_color)))
        conf_str = f" ({conf*100:.0f}%)" if conf > 0 else ""
        painter.drawText(px + 8, py + 34, f"{lbl}{conf_str}")

        if detail:
            painter.setFont(QFont("Consolas", 8))
            painter.setPen(QPen(QColor(200, 210, 220, 210)))
            painter.drawText(QRect(px + 8, py + 42, box_w - 16, 30), Qt.TextWordWrap, detail)

    def _draw_movement_trail(self, painter: QPainter, visual: TrackVisual) -> None:
        pts = visual.trail
        n = len(pts)
        if n < 2:
            return
        base = self._config.accent_color
        for i in range(1, n):
            ratio = i / n
            col = QColor(int(base[0]), int(base[1]), int(base[2]), int(170 * ratio * visual.alpha))
            painter.setPen(QPen(col, max(1, int(2.5 * ratio)), Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(
                QPoint(int(pts[i - 1][0]), int(pts[i - 1][1])),
                QPoint(int(pts[i][0]), int(pts[i][1])),
            )

    def _draw_compact_tag(self, painter: QPainter, visual: TrackVisual) -> None:
        x1 = int(visual.smooth_x1)
        y1 = int(visual.smooth_y1)
        cfg = self._config
        attrs = visual.attribute_data or {}

        parts = [visual.display_id]
        if cfg.show_confidence:
            parts.append(f"{visual.confidence * 100:.0f}%")
        if cfg.show_dwell_time and "dwell_str" in attrs:
            parts.append(str(attrs["dwell_str"]))
        if attrs.get("action") and attrs["action"] != "NONE":
            parts.append(f"[{attrs['action']}]")
        if attrs.get("posture") == "FALLEN":
            parts.append("[FALL ALERT]")

        tag = "  ".join(parts)
        font = QFont("Consolas", max(8, int((cfg.font_size - 1) * cfg.scale)), QFont.Bold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(tag) + 12
        th = fm.height() + 4
        ty = max(4, y1 - th - 4)
        bg = self._make_qcolor(cfg.panel_color, visual.alpha * cfg.panel_opacity)
        border = self._make_qcolor(self._box_rgba(visual), visual.alpha * 0.85)
        painter.setBrush(QBrush(bg))
        painter.setPen(QPen(border, 1))
        painter.drawRoundedRect(QRect(x1, ty, tw, th), 3, 3)
        painter.setPen(QPen(self._make_qcolor(cfg.text_color, visual.alpha)))
        painter.drawText(QRect(x1 + 6, ty, tw - 12, th), Qt.AlignVCenter | Qt.AlignLeft, tag)

    def _draw_info_panel(
        self, painter: QPainter, visual: TrackVisual, panel_x: int, panel_y: int
    ) -> QRect:
        cfg = self._config
        lines = self._build_info_lines(visual)
        line_height = int(cfg.font_size * 1.55)
        header_height = int(cfg.font_size * 2.2)
        sep_height = 6
        panel_height = header_height + sep_height + len(lines) * line_height + 10
        panel_w = int(cfg.panel_width * cfg.scale)
        panel_rect = QRect(panel_x, panel_y, panel_w, panel_height)

        panel_color = self._make_qcolor(cfg.panel_color, visual.alpha * cfg.panel_opacity)
        painter.setBrush(QBrush(panel_color))
        border_color = self._make_qcolor(self._box_rgba(visual), visual.alpha * 0.7)
        painter.setPen(QPen(border_color, 1))
        painter.drawRoundedRect(panel_rect, 4, 4)

        font_header = QFont("Consolas", int(cfg.font_size * 1.2 * cfg.scale), QFont.Bold)
        painter.setFont(font_header)
        accent = self._make_qcolor(cfg.accent_color, visual.alpha)
        painter.setPen(QPen(accent))
        header_rect = QRect(panel_x + 8, panel_y + 4, panel_w - 16, header_height)
        painter.drawText(header_rect, Qt.AlignVCenter | Qt.AlignLeft, visual.display_id)

        sep_y = panel_y + header_height + 2
        painter.setPen(QPen(self._make_qcolor(cfg.accent_color, visual.alpha * 0.4), 1))
        painter.drawLine(panel_x + 6, sep_y, panel_x + panel_w - 6, sep_y)

        painter.setFont(QFont("Consolas", max(8, int((cfg.font_size - 1) * cfg.scale))))
        text_color = self._make_qcolor(cfg.text_color, visual.alpha)
        label_color = self._make_qcolor(COLOR_GRAY, visual.alpha)

        y_cursor = sep_y + sep_height
        for label, value, color_hint in lines:
            label_rect = QRect(panel_x + 8, y_cursor, int(panel_w * 0.44), line_height)
            value_rect = QRect(panel_x + int(panel_w * 0.46), y_cursor, int(panel_w * 0.50), line_height)

            painter.setPen(QPen(label_color))
            painter.drawText(label_rect, Qt.AlignVCenter | Qt.AlignLeft, label)

            if color_hint == "accent":
                val_qcolor = self._make_qcolor(cfg.accent_color, visual.alpha)
            elif color_hint == "green":
                val_qcolor = self._make_qcolor(COLOR_GREEN, visual.alpha)
            elif color_hint == "amber":
                val_qcolor = self._make_qcolor(COLOR_AMBER, visual.alpha)
            elif color_hint == "red":
                val_qcolor = self._make_qcolor(COLOR_CRIMSON, visual.alpha)
            else:
                val_qcolor = text_color

            painter.setPen(QPen(val_qcolor))
            painter.drawText(value_rect, Qt.AlignVCenter | Qt.AlignLeft, value)
            y_cursor += line_height

        return panel_rect

    def _draw_leader_line(self, painter: QPainter, box_rect: QRect, panel_rect: QRect) -> None:
        box_right = box_rect.right()
        box_mid_y = box_rect.top() + box_rect.height() // 2
        panel_left = panel_rect.left()
        panel_mid_y = panel_rect.top() + panel_rect.height() // 2
        if panel_rect.right() < box_rect.left():
            box_right = box_rect.left()
            panel_left = panel_rect.right()
        pen = QPen(QColor(*self._config.accent_color[:3], 120), 1, Qt.DashLine)
        pen.setDashPattern([4, 4])
        painter.setPen(pen)
        painter.drawLine(QPoint(box_right, box_mid_y), QPoint(panel_left, panel_mid_y))

    def _draw_guard_warning(self, painter: QPainter) -> None:
        with self._lock:
            message = self._guard_message
        sw = self._screen_geometry.width()
        bar_height = 58
        pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 3.5)
        alpha = int(170 + 75 * pulse)

        gradient = QLinearGradient(0, 0, sw, 0)
        gradient.setColorAt(0.0, QColor(200, 0, 20, alpha))
        gradient.setColorAt(0.5, QColor(255, 80, 0, alpha))
        gradient.setColorAt(1.0, QColor(200, 0, 20, alpha))

        bar_y = (self._screen_geometry.height() - bar_height) // 2
        bar_rect = QRect(0, bar_y, sw, bar_height)
        painter.setBrush(QBrush(gradient))
        painter.setPen(Qt.NoPen)
        painter.drawRect(bar_rect)

        painter.setFont(QFont("Consolas", 16, QFont.Bold))
        painter.setPen(QPen(QColor(255, 255, 255, 245)))
        painter.drawText(bar_rect, Qt.AlignCenter, "GAME DETECTED — ANALYTICS PAUSED")

        if message:
            sub_rect = QRect(0, bar_y + bar_height, sw, 28)
            painter.setFont(QFont("Consolas", 10, QFont.Bold))
            painter.setPen(QPen(QColor(255, 210, 140, 220)))
            painter.drawText(sub_rect, Qt.AlignCenter, message)

    def _draw_session_stats(self, painter: QPainter) -> None:
        with self._lock:
            stats = dict(self._session_stats)
            language = self._config.language
            font_size = self._config.font_size

        fps = stats.get("fps", 0.0)
        active = stats.get("active_tracks", stats.get("tracks", 0))
        if "duration" in stats and isinstance(stats["duration"], str):
            time_str = stats["duration"]
        else:
            session_secs = stats.get("session_time", 0.0)
            time_str = f"{int(session_secs)//60:02d}:{int(session_secs)%60:02d}"

        lines = [
            f"{_label('FPS', language)}: {fps:.1f}",
            f"{_label('TRACKS', language)}: {active}",
            f"{_label('SESSION', language)}: {time_str}",
        ]
        painter.setFont(QFont("Consolas", max(8, font_size - 2)))
        line_h = int(font_size * 1.5)
        margin, panel_w = 8, 165
        panel_h = len(lines) * line_h + 8
        painter.setBrush(QBrush(QColor(12, 10, 16, 175)))
        painter.setPen(QPen(self._make_qcolor(self._config.accent_color, 0.5), 1))
        painter.drawRoundedRect(QRect(margin, margin, panel_w, panel_h), 4, 4)

        painter.setPen(QPen(QColor(225, 230, 240, 220)))
        for i, line in enumerate(lines):
            painter.drawText(
                QRect(margin + 8, margin + 4 + i * line_h, panel_w - 12, line_h),
                Qt.AlignVCenter | Qt.AlignLeft,
                line,
            )

    def _draw_pause_indicator(self, painter: QPainter) -> None:
        with self._lock:
            language = self._config.language
            font_size = self._config.font_size
        sw = self._screen_geometry.width()
        label = _label("PAUSED", language)
        painter.setFont(QFont("Consolas", font_size + 2, QFont.Bold))
        text_width = painter.fontMetrics().horizontalAdvance(label) + 32
        pill_rect = QRect((sw - text_width) // 2, 12, text_width, 28)
        painter.setBrush(QBrush(QColor(255, 191, 0, 180)))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(pill_rect, 6, 6)
        painter.setPen(QPen(QColor(10, 10, 10, 240)))
        painter.drawText(pill_rect, Qt.AlignCenter, label)

    def _calculate_panel_position(
        self, bbox: tuple, occupied_rects: Optional[list[QRect]] = None
    ) -> tuple[int, int]:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        gap = 10
        cfg = self._config
        panel_w = int(cfg.panel_width * cfg.scale)
        est_h = int(cfg.font_size * 1.55) * 11 + int(cfg.font_size * 2.2) + 16
        sw = self._screen_geometry.width()
        sh = self._screen_geometry.height()

        candidates_x = []
        if x2 + gap + panel_w <= sw:
            candidates_x.append(x2 + gap)
        if x1 - gap - panel_w >= 0:
            candidates_x.append(x1 - gap - panel_w)
        if not candidates_x:
            candidates_x.append(max(4, min(sw - panel_w - 4, x2 + gap)))

        base_y = max(4, min(y1, sh - est_h - 4))
        occupied = occupied_rects or []
        for cx in candidates_x:
            for dy in (0, est_h + 8, -(est_h + 8), (est_h + 8) * 2):
                cy = max(4, min(base_y + dy, sh - est_h - 4))
                cand = QRect(cx, cy, panel_w, est_h)
                if not any(cand.intersects(occ) for occ in occupied):
                    return cx, cy
        return candidates_x[0], base_y

    def _build_info_lines(self, visual: TrackVisual) -> list[tuple[str, str, str]]:
        lang = self._config.language
        attrs = visual.attribute_data or {}

        conf_pct = f"{visual.confidence * 100:.0f}%"
        conf_hint = "green" if visual.confidence > 0.7 else ("accent" if visual.confidence > 0.5 else "amber")

        posture = str(attrs.get("posture", "UNKNOWN"))
        posture_hint = "red" if posture == "FALLEN" else "default"

        action = str(attrs.get("action", "NONE"))
        action_hint = "amber" if action != "NONE" else "default"

        dist_lbl = attrs.get("distance", "")
        sc = attrs.get("screen_scale", 0)
        scale_str = f"{dist_lbl} ({sc}%)" if dist_lbl else f"{sc}%"

        return [
            (_label("POSTURE", lang), posture, posture_hint),
            (_label("ACTION", lang), action, action_hint),
            (_label("HEAD_GAZE", lang), str(attrs.get("head_gaze", "UNKNOWN")), "default"),
            (_label("HELD_ITEM", lang), str(attrs.get("held_item") or "None"), "accent" if attrs.get("held_item") else "default"),
            (_label("FACE_STATUS", lang), str(attrs.get("face_status", "N/A")), "default"),
            (_label("UPPER_COLOR", lang), str(attrs.get("upper_color", "N/A")), "default"),
            (_label("LOWER_COLOR", lang), str(attrs.get("lower_color", "N/A")), "default"),
            (_label("MOVEMENT", lang), str(attrs.get("movement", "N/A")), "default"),
            (_label("SCREEN_SCALE", lang), scale_str, "default"),
            (_label("DWELL", lang), str(attrs.get("dwell_str", "00:00")), "default"),
            (_label("CONFIDENCE", lang), conf_pct, conf_hint),
        ]


def create_overlay(
    screen_index: int = 0,
    config: Optional[HUDConfig] = None,
) -> HUDOverlay:
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("A QApplication must exist before calling create_overlay().")
    screens = app.screens()
    if not screens:
        raise RuntimeError("No screens detected by QApplication.")
    index = max(0, min(screen_index, len(screens) - 1))
    geometry: QRect = screens[index].geometry()
    cfg = config if config is not None else HUDConfig()
    return HUDOverlay(screen_geometry=geometry, config=cfg)
