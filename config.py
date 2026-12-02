# -*- coding: utf-8 -*-
"""
VISION HUD — Configuration Manager
====================================
Centralized configuration system with JSON persistence, validation,
performance profiles, HUD themes, and protected process lists.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application Constants
# ---------------------------------------------------------------------------
APP_NAME: str = "Vision HUD"
APP_VERSION: str = "2.0.0"

DEFAULT_MODEL: str = "yolov8n-pose.pt"
DEFAULT_OBJECT_MODEL: str = "yolov8n.pt"
DEFAULT_CONFIDENCE: float = 0.45
DEFAULT_IOU: float = 0.45
DEFAULT_CAPTURE_FPS: int = 30
DEFAULT_DETECTION_FPS: int = 15
DEFAULT_MONITOR: int = 0
DEFAULT_RESOLUTION: List[int] = [1280, 720]

SUPPORTED_MODELS: List[str] = [
    "yolov8n-pose.pt",
    "yolov8s-pose.pt",
    "yolov8m-pose.pt",
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolo11n-pose.pt",
    "yolo11n.pt",
    "yolo11s.pt",
]

# ---------------------------------------------------------------------------
# HUD Theme Presets (RGBA tuples for PyQt5 QColor)
# ---------------------------------------------------------------------------
HUD_THEMES: Dict[str, Dict[str, Any]] = {
    "Tactical": {
        "box_color": (0, 255, 255, 220),
        "text_color": (255, 255, 255, 225),
        "panel_color": (10, 14, 24, 190),
        "accent_color": (30, 144, 255, 225),
        "skeleton_color": (0, 255, 255, 200),
    },
    "Crimson Red": {
        "box_color": (255, 45, 65, 235),
        "text_color": (255, 240, 242, 235),
        "panel_color": (20, 8, 12, 200),
        "accent_color": (255, 90, 60, 230),
        "skeleton_color": (255, 60, 80, 215),
    },
    "Tactical Red": {
        "box_color": (220, 38, 38, 230),
        "text_color": (248, 250, 252, 230),
        "panel_color": (15, 10, 14, 195),
        "accent_color": (248, 113, 113, 225),
        "skeleton_color": (251, 146, 60, 210),
    },
    "Cyberpunk": {
        "box_color": (0, 255, 213, 230),
        "text_color": (255, 255, 255, 235),
        "panel_color": (18, 8, 32, 195),
        "accent_color": (255, 0, 170, 225),
        "skeleton_color": (255, 0, 170, 205),
    },
    "Professional": {
        "box_color": (56, 189, 248, 220),
        "text_color": (241, 245, 249, 230),
        "panel_color": (15, 23, 42, 195),
        "accent_color": (14, 165, 233, 225),
        "skeleton_color": (56, 189, 248, 195),
    },
    "Clean Analytics": {
        "box_color": (16, 185, 129, 215),
        "text_color": (248, 250, 252, 225),
        "panel_color": (12, 18, 28, 180),
        "accent_color": (52, 211, 153, 220),
        "skeleton_color": (52, 211, 153, 195),
    },
    "Minimal": {
        "box_color": (220, 230, 240, 200),
        "text_color": (240, 244, 248, 220),
        "panel_color": (16, 18, 24, 165),
        "accent_color": (148, 163, 184, 210),
        "skeleton_color": (203, 213, 225, 185),
    },
}

# ---------------------------------------------------------------------------
# Performance Profiles
# ---------------------------------------------------------------------------
PERFORMANCE_PROFILES: Dict[str, Dict[str, Any]] = {
    "LOW": {
        "capture_fps": 15,
        "detection_fps": 8,
        "resolution": [640, 360],
        "input_size": 320,
        "use_gpu": False,
        "fp16": False,
    },
    "BALANCED": {
        "capture_fps": 30,
        "detection_fps": 15,
        "resolution": [1280, 720],
        "input_size": 640,
        "use_gpu": True,
        "fp16": False,
    },
    "HIGH": {
        "capture_fps": 60,
        "detection_fps": 30,
        "resolution": [1920, 1080],
        "input_size": 640,
        "use_gpu": True,
        "fp16": True,
    },
    "CUSTOM": {
        "capture_fps": 30,
        "detection_fps": 15,
        "resolution": [1280, 720],
        "input_size": 640,
        "use_gpu": True,
        "fp16": False,
    },
}

# ---------------------------------------------------------------------------
# Protected Processes (All Games & Anti-Cheat — strictly enforced)
# ---------------------------------------------------------------------------
PROTECTED_PROCESSES: List[str] = [
    "hl.exe",              # Half-Life / Counter-Strike 1.6
    "cstrike.exe",         # CS 1.6 variants
    "cs2.exe",
    "csgo.exe",
    "valorant.exe",
    "valorant-win64-shipping.exe",
    "pubg.exe",
    "tslgame.exe",
    "r5apex.exe",
    "fortnite.exe",
    "fortniteclient-win64-shipping.exe",
    "rainbowsix.exe",
    "rainbowsix_vulkan.exe",
    "modernwarfare.exe",
    "cod.exe",
    "rustclient.exe",
    "escapefromtarkov.exe",
    "escapetarkov.exe",
    "overwatch.exe",
    "overwatch2.exe",
    "battleye.exe",
    "beservice.exe",
    "easyanticheat.exe",
    "anticheatexpert.exe",
    "vgc.exe",
    "faceit.exe",
]

# ---------------------------------------------------------------------------
# Default Configuration Schema
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: Dict[str, Any] = {
    "app_version": APP_VERSION,
    "first_run_completed": False,
    "language": "en",
    "source_type": "screen",        # "screen" | "webcam" | "video"
    "webcam_index": 0,
    "video_path": "",
    "model": DEFAULT_MODEL,
    "object_model": DEFAULT_OBJECT_MODEL,
    "object_detection_enabled": True,
    "cursor_inspect_enabled": True,
    "offline_vlm_enabled": False,
    "offline_vlm_model": "llava",
    "confidence": DEFAULT_CONFIDENCE,
    "iou": DEFAULT_IOU,
    "capture_fps": DEFAULT_CAPTURE_FPS,
    "detection_fps": DEFAULT_DETECTION_FPS,
    "input_size": 640,
    "monitor": DEFAULT_MONITOR,
    "capture_region": None,
    "theme": "Crimson Red",
    "performance_profile": "BALANCED",
    "device": "auto",
    "use_gpu": True,
    "fp16": False,
    "adaptive_performance": True,
    "resolution": list(DEFAULT_RESOLUTION),
    "hud_scale": 1.0,
    "hud_opacity": 0.88,
    "box_thickness": 2,
    "corner_length": 20,
    "panel_width": 235,
    "font_size": 11,
    "animation_speed": 1.0,
    "show_fps": True,
    "show_labels": True,
    "show_confidence": True,
    "show_panel": True,
    "show_trails": True,
    "show_skeleton": True,
    "show_reticle": True,
    "show_velocity_vector": True,
    "show_proximity_lines": True,
    "show_dwell_time": True,
    "proximity_threshold_px": 220,
    "zone_enabled": False,
    "zone_rect": [200, 180, 620, 560],
    "audio_alerts": False,
    "track_buffer": 30,
    "game_detection_enabled": True,
    "protected_processes": list(PROTECTED_PROCESSES),
}


class ConfigManager:
    """Thread-safe configuration manager with atomic JSON persistence."""

    def __init__(self, config_dir: Optional[str] = None) -> None:
        base = Path(__file__).parent.resolve()
        self.config_dir: Path = Path(config_dir) if config_dir else (base / "config")
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path: Path = self.config_dir / "settings.json"
        self._lock = threading.RLock()
        self._settings: Dict[str, Any] = deepcopy(DEFAULT_CONFIG)
        self.corrupt_loaded: bool = False
        self.load()

    def load(self) -> bool:
        """Load configuration from settings.json; fall back to defaults on error."""
        with self._lock:
            if not self.settings_path.exists():
                self._settings = deepcopy(DEFAULT_CONFIG)
                return False
            try:
                with open(self.settings_path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                if not isinstance(raw, dict):
                    raise ValueError("settings.json root must be a JSON object")
                merged = deepcopy(DEFAULT_CONFIG)
                merged.update(raw)
                procs = merged.get("protected_processes", PROTECTED_PROCESSES)
                if isinstance(procs, list):
                    norm = {str(p).strip().lower() for p in procs if str(p).strip()}
                    # Ensure mandatory game safety processes are always included
                    norm.update({"hl.exe", "cstrike.exe"})
                    merged["protected_processes"] = sorted(norm)
                else:
                    merged["protected_processes"] = list(PROTECTED_PROCESSES)
                self._settings = merged
                self.corrupt_loaded = False
                return True
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                logger.warning(
                    "Corrupt or unreadable settings.json (%s). Falling back to defaults.",
                    exc,
                )
                self.corrupt_loaded = True
                try:
                    backup = self.settings_path.with_suffix(".json.corrupt.bak")
                    shutil.copy2(self.settings_path, backup)
                except OSError:
                    pass
                self._settings = deepcopy(DEFAULT_CONFIG)
                return False

    def save(self) -> bool:
        """Persist settings atomically to settings.json."""
        with self._lock:
            try:
                self.config_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = self.settings_path.with_suffix(".json.tmp")
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    json.dump(self._settings, fh, ensure_ascii=False, indent=4)
                tmp_path.replace(self.settings_path)
                return True
            except OSError as exc:
                logger.error("Failed to save settings to %s: %s", self.settings_path, exc)
                return False

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return deepcopy(self._settings.get(key, default))

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._settings[key] = value

    def get_all(self) -> Dict[str, Any]:
        with self._lock:
            return deepcopy(self._settings)

    def reset_to_defaults(self) -> None:
        with self._lock:
            self._settings = deepcopy(DEFAULT_CONFIG)

    def apply_profile(self, profile_name: str) -> bool:
        key = profile_name.upper()
        if key not in PERFORMANCE_PROFILES:
            return False
        with self._lock:
            prof = PERFORMANCE_PROFILES[key]
            self._settings["performance_profile"] = key
            if key != "CUSTOM":
                for k, v in prof.items():
                    self._settings[k] = deepcopy(v)
        return True

    def get_protected_processes(self) -> List[str]:
        with self._lock:
            return list(self._settings.get("protected_processes", []))

    def add_protected_process(self, process_name: str) -> bool:
        clean = process_name.strip().lower()
        if not clean:
            return False
        with self._lock:
            procs = self._settings.setdefault("protected_processes", [])
            if clean in [p.lower() for p in procs]:
                return False
            procs.append(clean)
            return True

    def remove_protected_process(self, process_name: str) -> bool:
        clean = process_name.strip().lower()
        with self._lock:
            procs = self._settings.get("protected_processes", [])
            new_procs = [p for p in procs if p.lower() != clean]
            if len(new_procs) == len(procs):
                return False
            self._settings["protected_processes"] = new_procs
            return True

    def validate_config(self) -> List[str]:
        errors: List[str] = []
        with self._lock:
            conf = self._settings.get("confidence", DEFAULT_CONFIDENCE)
            if not isinstance(conf, (int, float)) or not (0.05 <= float(conf) <= 1.0):
                errors.append(f"Invalid confidence threshold: {conf} (expected 0.05..1.0)")

            iou = self._settings.get("iou", DEFAULT_IOU)
            if not isinstance(iou, (int, float)) or not (0.05 <= float(iou) <= 1.0):
                errors.append(f"Invalid IoU threshold: {iou} (expected 0.05..1.0)")

            cap_fps = self._settings.get("capture_fps", DEFAULT_CAPTURE_FPS)
            if not isinstance(cap_fps, int) or not (1 <= cap_fps <= 240):
                errors.append(f"Invalid capture_fps: {cap_fps} (expected 1..240)")

            det_fps = self._settings.get("detection_fps", DEFAULT_DETECTION_FPS)
            if not isinstance(det_fps, int) or not (1 <= det_fps <= 240):
                errors.append(f"Invalid detection_fps: {det_fps} (expected 1..240)")

            scale = self._settings.get("hud_scale", 1.0)
            if not isinstance(scale, (int, float)) or not (0.3 <= float(scale) <= 3.0):
                errors.append(f"Invalid hud_scale: {scale} (expected 0.3..3.0)")

            lang = self._settings.get("language", "en")
            if lang not in ("en", "az"):
                errors.append(f"Unsupported language: {lang}")

        return errors
