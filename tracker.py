# -*- coding: utf-8 -*-
"""
VISION HUD — ByteTrack Multi-Person & Pose Analytics Tracker
==============================================================
Session-scoped person tracking using two-stage ByteTrack association.
Includes pose-based posture, raised-arm/hand-to-face gestures, head gaze,
velocity vectors, dwell time, held-object matching, and crowd proximity.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from detector import Detection, ObjectDetection
from utils import bbox_iou

logger = logging.getLogger("vision_hud.tracker")

# COCO 17-keypoint indices
KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16


@dataclass
class TrackInfo:
    """Active per-session tracked person record."""
    track_id: int
    display_id: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    first_seen: float = field(default_factory=time.perf_counter)
    last_seen: float = field(default_factory=time.perf_counter)
    lost_frames: int = 0
    hits: int = 1
    trail: Deque[Tuple[int, int, float]] = field(default_factory=lambda: deque(maxlen=40))
    keypoints: Optional[List[Tuple[float, float, float]]] = None
    held_item: str = ""

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def dwell_seconds(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

    def push_position(self) -> None:
        cx, cy = self.center
        self.trail.append((cx, cy, time.perf_counter()))


def _kp_valid(kps: Optional[List[Tuple[float, float, float]]], idx: int, min_conf: float = 0.35) -> bool:
    return (
        kps is not None
        and 0 <= idx < len(kps)
        and kps[idx][2] >= min_conf
        and (kps[idx][0] > 0 or kps[idx][1] > 0)
    )


def analyze_posture(
    kps: Optional[List[Tuple[float, float, float]]],
    bbox: Tuple[int, int, int, int],
) -> str:
    """Classify posture strictly from verified pose keypoints; UNKNOWN otherwise."""
    if not kps or len(kps) < 17:
        return "UNKNOWN"

    # Torso midpoint & hips/knees/ankles
    has_l_sh = _kp_valid(kps, KP_L_SHOULDER)
    has_r_sh = _kp_valid(kps, KP_R_SHOULDER)
    has_l_hip = _kp_valid(kps, KP_L_HIP)
    has_r_hip = _kp_valid(kps, KP_R_HIP)
    has_l_knee = _kp_valid(kps, KP_L_KNEE)
    has_r_knee = _kp_valid(kps, KP_R_KNEE)
    has_l_ank = _kp_valid(kps, KP_L_ANKLE)
    has_r_ank = _kp_valid(kps, KP_R_ANKLE)

    if not ((has_l_sh or has_r_sh) and (has_l_hip or has_r_hip)):
        return "UNKNOWN"

    sh_x = (
        (kps[KP_L_SHOULDER][0] + kps[KP_R_SHOULDER][0]) / 2
        if (has_l_sh and has_r_sh)
        else (kps[KP_L_SHOULDER][0] if has_l_sh else kps[KP_R_SHOULDER][0])
    )
    sh_y = (
        (kps[KP_L_SHOULDER][1] + kps[KP_R_SHOULDER][1]) / 2
        if (has_l_sh and has_r_sh)
        else (kps[KP_L_SHOULDER][1] if has_l_sh else kps[KP_R_SHOULDER][1])
    )
    hip_x = (
        (kps[KP_L_HIP][0] + kps[KP_R_HIP][0]) / 2
        if (has_l_hip and has_r_hip)
        else (kps[KP_L_HIP][0] if has_l_hip else kps[KP_R_HIP][0])
    )
    hip_y = (
        (kps[KP_L_HIP][1] + kps[KP_R_HIP][1]) / 2
        if (has_l_hip and has_r_hip)
        else (kps[KP_L_HIP][1] if has_l_hip else kps[KP_R_HIP][1])
    )

    dx_torso = abs(sh_x - hip_x)
    dy_torso = abs(hip_y - sh_y)
    torso_len = math.hypot(dx_torso, dy_torso)
    if torso_len < 8.0:
        return "UNKNOWN"

    # Horizontal torso -> lying / fallen
    if dx_torso > dy_torso * 1.35:
        return "FALLEN"

    if has_l_knee or has_r_knee:
        knee_y = (
            (kps[KP_L_KNEE][1] + kps[KP_R_KNEE][1]) / 2
            if (has_l_knee and has_r_knee)
            else (kps[KP_L_KNEE][1] if has_l_knee else kps[KP_R_KNEE][1])
        )
        hip_to_knee_y = abs(knee_y - hip_y)
        if hip_to_knee_y < dy_torso * 0.45:
            if has_l_ank or has_r_ank:
                ank_y = (
                    (kps[KP_L_ANKLE][1] + kps[KP_R_ANKLE][1]) / 2
                    if (has_l_ank and has_r_ank)
                    else (kps[KP_L_ANKLE][1] if has_l_ank else kps[KP_R_ANKLE][1])
                )
                if abs(ank_y - knee_y) < dy_torso * 0.55:
                    return "CROUCHING"
            return "SITTING"

    return "STANDING"


def analyze_gesture(
    kps: Optional[List[Tuple[float, float, float]]],
    held_item: str = "",
) -> str:
    """Detect raised arms or hand-to-face proximity from keypoints."""
    if not kps or len(kps) < 17:
        return "NONE"

    l_up = _kp_valid(kps, KP_L_WRIST) and _kp_valid(kps, KP_L_SHOULDER) and kps[KP_L_WRIST][1] < kps[KP_L_SHOULDER][1] - 12
    r_up = _kp_valid(kps, KP_R_WRIST) and _kp_valid(kps, KP_R_SHOULDER) and kps[KP_R_WRIST][1] < kps[KP_R_SHOULDER][1] - 12

    if l_up and r_up:
        return "HANDS UP"

    # Check hand-to-face proximity before single-arm raise (calling/drinking puts wrist near face)
    if _kp_valid(kps, KP_NOSE):
        nx, ny = kps[KP_NOSE][0], kps[KP_NOSE][1]
        face_scale = 35.0
        if _kp_valid(kps, KP_L_SHOULDER) and _kp_valid(kps, KP_R_SHOULDER):
            face_scale = max(25.0, abs(kps[KP_L_SHOULDER][0] - kps[KP_R_SHOULDER][0]) * 0.45)

        for w_idx in (KP_L_WRIST, KP_R_WRIST):
            if _kp_valid(kps, w_idx):
                dist = math.hypot(kps[w_idx][0] - nx, kps[w_idx][1] - ny)
                if dist <= face_scale:
                    if held_item in ("Cell Phone",):
                        return "CALLING"
                    if held_item in ("Cup", "Bottle", "Wine Glass"):
                        return "DRINKING"
                    return "HAND-TO-FACE"

    if l_up:
        return "L-ARM UP"
    if r_up:
        return "R-ARM UP"

    return "NONE"


def analyze_head_gaze(kps: Optional[List[Tuple[float, float, float]]]) -> str:
    """Estimate head facing direction from nose & ear/eye symmetry."""
    if not kps or len(kps) < 5 or not _kp_valid(kps, KP_NOSE):
        return "UNKNOWN"
    nx = kps[KP_NOSE][0]
    has_l_ear = _kp_valid(kps, KP_L_EAR, 0.25)
    has_r_ear = _kp_valid(kps, KP_R_EAR, 0.25)

    if has_l_ear and has_r_ear:
        dl = abs(nx - kps[KP_L_EAR][0])
        dr = abs(kps[KP_R_EAR][0] - nx)
        ratio = dl / max(1.0, dr)
        if 0.55 <= ratio <= 1.8:
            return "FACING"
        return "LOOKING LEFT" if dl < dr else "LOOKING RIGHT"
    if has_l_ear and not has_r_ear:
        return "LOOKING RIGHT"
    if has_r_ear and not has_l_ear:
        return "LOOKING LEFT"
    if _kp_valid(kps, KP_L_EYE) and _kp_valid(kps, KP_R_EYE):
        return "FACING"
    return "UNKNOWN"


class TrackManager:
    """Thread-safe ByteTrack-inspired session tracker."""

    def __init__(
        self,
        max_lost_frames: int = 30,
        high_thresh: float = 0.5,
        iou_thresh: float = 0.25,
    ) -> None:
        self._lock = threading.Lock()
        self._max_lost = max(1, int(max_lost_frames))
        self._high_thresh = float(high_thresh)
        self._iou_thresh = float(iou_thresh)

        self._tracks: Dict[int, TrackInfo] = {}
        self._next_id: int = 1
        self._total_tracked: int = 0
        self._session_start: float = time.perf_counter()

    def update(self, detections: List[Detection]) -> List[TrackInfo]:
        with self._lock:
            now = time.perf_counter()
            for tr in self._tracks.values():
                tr.lost_frames += 1

            high_dets = [d for d in detections if d.confidence >= self._high_thresh]
            low_dets = [d for d in detections if d.confidence < self._high_thresh]
            matched_track_ids: set = set()

            self._match_stage(high_dets, matched_track_ids, now, create_new=True)
            self._match_stage(low_dets, matched_track_ids, now, create_new=False)

            expired = [
                tid for tid, tr in self._tracks.items()
                if tr.lost_frames > self._max_lost
            ]
            for tid in expired:
                del self._tracks[tid]

            return [tr for tr in self._tracks.values() if tr.lost_frames == 0]

    def _match_stage(
        self,
        dets: List[Detection],
        matched_tids: set,
        now: float,
        create_new: bool,
    ) -> None:
        sorted_dets = sorted(dets, key=lambda d: d.confidence, reverse=True)
        for det in sorted_dets:
            det_box = (det.x1, det.y1, det.x2, det.y2)
            best_iou = self._iou_thresh
            best_tid: Optional[int] = None

            for tid, tr in self._tracks.items():
                if tid in matched_tids:
                    continue
                score = bbox_iou(det_box, tr.bbox)
                if score > best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is not None:
                tr = self._tracks[best_tid]
                tr.bbox = det_box
                tr.confidence = det.confidence
                tr.last_seen = now
                tr.lost_frames = 0
                tr.hits += 1
                tr.keypoints = det.keypoints
                tr.push_position()
                det.track_id = best_tid
                matched_tids.add(best_tid)
            elif create_new:
                tid = self._next_id
                self._next_id += 1
                self._total_tracked += 1
                tr = TrackInfo(
                    track_id=tid,
                    display_id=f"PERSON #{tid:03d}",
                    bbox=det_box,
                    confidence=det.confidence,
                    first_seen=now,
                    last_seen=now,
                    keypoints=det.keypoints,
                )
                tr.push_position()
                self._tracks[tid] = tr
                det.track_id = tid
                matched_tids.add(tid)

    def associate_objects(self, objects: List[ObjectDetection]) -> None:
        """Associate detected objects (phone, cup, laptop, etc.) with overlapping tracks."""
        with self._lock:
            for tr in self._tracks.values():
                if tr.lost_frames > 0:
                    continue
                tx1, ty1, tx2, ty2 = tr.bbox
                # Slightly expand person box to catch held items near edges
                pad = 16
                expanded = (tx1 - pad, ty1 - pad, tx2 + pad, ty2 + pad)
                best_item = ""
                best_conf = 0.0
                for obj in objects:
                    ox, oy = (obj.x1 + obj.x2) // 2, (obj.y1 + obj.y2) // 2
                    if expanded[0] <= ox <= expanded[2] and expanded[1] <= oy <= expanded[3]:
                        if obj.confidence > best_conf:
                            best_conf = obj.confidence
                            best_item = obj.label
                tr.held_item = best_item

    def get_track(self, track_id: int) -> Optional[TrackInfo]:
        with self._lock:
            return self._tracks.get(track_id)

    def analyze_movement(self, track_id: int) -> Dict[str, object]:
        """Classify movement state + velocity vector (vx, vy) from recent trail."""
        with self._lock:
            tr = self._tracks.get(track_id)
            if tr is None or len(tr.trail) < 4:
                return {"status": "UNKNOWN", "confidence": 0.0, "vx": 0.0, "vy": 0.0}
            pts = list(tr.trail)

        t_now = pts[-1][2]
        recent = [(x, y, t) for x, y, t in pts if (t_now - t) <= 1.2]
        if len(recent) < 3:
            return {"status": "UNKNOWN", "confidence": 0.0, "vx": 0.0, "vy": 0.0}

        dist = 0.0
        for i in range(1, len(recent)):
            dist += math.hypot(recent[i][0] - recent[i - 1][0], recent[i][1] - recent[i - 1][1])

        dt = recent[-1][2] - recent[0][2]
        if dt <= 0.05:
            return {"status": "UNKNOWN", "confidence": 0.0, "vx": 0.0, "vy": 0.0}

        vx = (recent[-1][0] - recent[0][0]) / dt
        vy = (recent[-1][1] - recent[0][1]) / dt
        speed = dist / dt

        if speed < 3.0:
            status, conf = "STATIONARY", 0.85
        elif speed < 14.0:
            status, conf = "STANDING", 0.72
        elif speed < 60.0:
            status, conf = "WALKING", 0.82
        else:
            status, conf = "MOVING", 0.88
        return {"status": status, "confidence": conf, "vx": round(vx, 1), "vy": round(vy, 1)}

    @staticmethod
    def estimate_distance(bbox: Tuple[int, int, int, int], frame_h: int) -> Dict[str, object]:
        if frame_h <= 0:
            return {"label": "MEDIUM", "screen_scale": 0}
        height_px = max(0, bbox[3] - bbox[1])
        pct = max(0, min(100, int(round((height_px / frame_h) * 100.0))))
        if pct >= 50:
            label = "CLOSE"
        elif pct >= 20:
            label = "MEDIUM"
        else:
            label = "FAR"
        return {"label": label, "screen_scale": pct}

    @staticmethod
    def compute_proximity_pairs(
        tracks: List[TrackInfo], threshold_px: float = 220.0
    ) -> List[Tuple[int, int, float]]:
        """Return pairs of track IDs whose centres are closer than threshold_px."""
        pairs: List[Tuple[int, int, float]] = []
        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                c1 = tracks[i].center
                c2 = tracks[j].center
                d = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
                if d <= threshold_px:
                    pairs.append((tracks[i].track_id, tracks[j].track_id, round(d, 1)))
        return pairs

    def get_session_stats(self) -> Dict[str, object]:
        with self._lock:
            active = sum(1 for tr in self._tracks.values() if tr.lost_frames == 0)
            return {
                "total_tracked": self._total_tracked,
                "currently_active": active,
                "session_duration_seconds": round(time.perf_counter() - self._session_start, 2),
            }

    def clear_session(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._next_id = 1
            self._total_tracked = 0
            self._session_start = time.perf_counter()
        logger.info("TrackManager session cleared.")
