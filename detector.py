# -*- coding: utf-8 -*-
"""
VISION HUD — Human Pose & Multi-Object Detection Engine
=========================================================
Supports Ultralytics YOLO Pose models (17 keypoints) and multi-class
object detection for held/nearby items (phone, cup, bottle, laptop, car, etc.).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    _HAS_NUMPY = False

if TYPE_CHECKING:
    import numpy as np  # noqa: F811

from utils import FPSCounter, bbox_area, clamp_box

logger = logging.getLogger("vision_hud.detector")

PERSON_CLASS_ID = 0

# COCO object classes relevant for interactive person/desktop/scene analysis
INTERACTIVE_OBJECT_CLASSES = {
    2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck",
    24: "Backpack", 25: "Umbrella", 26: "Handbag", 28: "Suitcase",
    39: "Bottle", 40: "Wine Glass", 41: "Cup", 42: "Fork", 43: "Knife", 44: "Spoon", 45: "Bowl",
    63: "Laptop", 64: "Mouse", 65: "Remote", 66: "Keyboard", 67: "Cell Phone",
    73: "Book", 74: "Clock", 76: "Scissors", 77: "Teddy Bear",
}


@dataclass
class Detection:
    """Single detected person bounding box, optional 17 pose keypoints, and metadata."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    track_id: Optional[int] = None
    timestamp: float = field(default_factory=time.perf_counter)
    keypoints: Optional[List[Tuple[float, float, float]]] = None


@dataclass
class ObjectDetection:
    """Single detected non-person object (held item, gadget, vehicle, etc.)."""
    class_id: int
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


class HumanDetector:
    """Ultralytics YOLO Pose + Person & Multi-Object Detector."""

    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        object_model_path: str = "yolov8n.pt",
        confidence: float = 0.45,
        iou_threshold: float = 0.45,
        detection_fps: int = 15,
        input_size: int = 640,
        device: str = "auto",
        use_fp16: bool = False,
        min_box_area: int = 400,
        object_detection_enabled: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._model_path = model_path
        self._object_model_path = object_model_path
        self._confidence = float(confidence)
        self._iou_threshold = float(iou_threshold)
        self._detection_fps = int(detection_fps)
        self._input_size = int(input_size)
        self._device_pref = device
        self._use_fp16 = bool(use_fp16)
        self._min_box_area = int(min_box_area)
        self._object_detection_enabled = bool(object_detection_enabled)

        self._model: Any = None
        self._obj_model: Any = None
        self._device: str = "cpu"
        self._loaded: bool = False
        self._enabled: bool = True
        self._last_error: str = ""
        self._fps_counter = FPSCounter(window=20)
        self._last_objects: List[ObjectDetection] = []
        self._obj_frame_counter: int = 0

    def start(self) -> bool:
        return self.load_model()

    def stop(self) -> None:
        with self._lock:
            self._model = None
            self._obj_model = None
            self._loaded = False
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        logger.info("HumanDetector stopped and resources released.")

    def load_model(self) -> bool:
        try:
            import torch
            from ultralytics import YOLO

            if self._device_pref == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            elif self._device_pref == "cuda" and not torch.cuda.is_available():
                logger.warning("GPU acceleration is unavailable. Switching to CPU mode.")
                dev = "cpu"
            else:
                dev = self._device_pref

            logger.info("Loading YOLO model '%s' on %s...", self._model_path, dev.upper())
            model = YOLO(self._model_path)
            model.to(dev)

            use_half = self._use_fp16 and dev == "cuda"
            dummy = np.zeros((self._input_size, self._input_size, 3), dtype=np.uint8)
            model.predict(
                dummy,
                classes=[PERSON_CLASS_ID],
                conf=self._confidence,
                iou=self._iou_threshold,
                imgsz=self._input_size,
                half=use_half,
                verbose=False,
            )

            obj_model = None
            is_pose = "pose" in self._model_path.lower()
            if self._object_detection_enabled:
                if is_pose:
                    try:
                        obj_model = YOLO(self._object_model_path)
                        obj_model.to(dev)
                        obj_model.predict(
                            dummy, conf=0.35, imgsz=320, half=use_half, verbose=False
                        )
                    except Exception as obj_exc:
                        logger.warning("Secondary object model not loaded (%s); continuing with pose only.", obj_exc)
                        obj_model = None
                else:
                    obj_model = model

            with self._lock:
                self._model = model
                self._obj_model = obj_model
                self._device = dev
                self._loaded = True
                self._last_error = ""
            logger.info("Model '%s' ready on %s.", self._model_path, dev.upper())
            return True

        except FileNotFoundError:
            msg = f"YOLO model file '{self._model_path}' not found."
            logger.error(msg)
            with self._lock:
                self._last_error = msg
                self._loaded = False
            return False
        except ImportError as exc:
            msg = f"Missing ML dependency ({exc}). Install ultralytics and torch."
            logger.error(msg)
            with self._lock:
                self._last_error = msg
                self._loaded = False
            return False
        except Exception as exc:
            msg = f"Model load failed: {exc}"
            logger.error(msg, exc_info=True)
            with self._lock:
                self._last_error = msg
                self._loaded = False
            return False

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect people (and pose keypoints if pose model) on a BGR frame."""
        if not self._enabled or frame is None or frame.size == 0:
            return []

        with self._lock:
            model = self._model
            obj_model = self._obj_model
            loaded = self._loaded
            dev = self._device
            conf_t = self._confidence
            iou_t = self._iou_threshold
            imgsz = self._input_size
            use_half = self._use_fp16 and dev == "cuda"
            obj_enabled = self._object_detection_enabled

        if not loaded or model is None:
            return []

        try:
            results = model.predict(
                frame,
                classes=[PERSON_CLASS_ID],
                conf=conf_t,
                iou=iou_t,
                imgsz=imgsz,
                half=use_half,
                verbose=False,
                stream=False,
            )
            h, w = frame.shape[:2]
            detections: List[Detection] = []
            ts = time.perf_counter()

            for res in results:
                if res.boxes is None:
                    continue
                kps_tensor = getattr(res, "keypoints", None)
                kps_xy = None
                kps_conf = None
                if kps_tensor is not None and kps_tensor.xy is not None:
                    kps_xy = kps_tensor.xy.cpu().numpy()
                    if kps_tensor.conf is not None:
                        kps_conf = kps_tensor.conf.cpu().numpy()

                for idx, box in enumerate(res.boxes):
                    if int(box.cls[0].item()) != PERSON_CLASS_ID:
                        continue
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = clamp_box(
                        int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]), w, h
                    )
                    if bbox_area(x1, y1, x2, y2) < self._min_box_area:
                        continue

                    person_kps: Optional[List[Tuple[float, float, float]]] = None
                    if kps_xy is not None and idx < len(kps_xy):
                        pts = kps_xy[idx]
                        confs = kps_conf[idx] if (kps_conf is not None and idx < len(kps_conf)) else None
                        person_kps = [
                            (
                                float(pts[k][0]),
                                float(pts[k][1]),
                                float(confs[k]) if confs is not None else 1.0,
                            )
                            for k in range(len(pts))
                        ]

                    detections.append(
                        Detection(
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            confidence=conf, timestamp=ts, keypoints=person_kps
                        )
                    )

            # Periodically refresh secondary object detections (every 3 detection cycles)
            if obj_enabled and obj_model is not None:
                self._obj_frame_counter += 1
                if self._obj_frame_counter >= 3:
                    self._obj_frame_counter = 0
                    self._last_objects = self._run_object_pass(
                        obj_model, frame, w, h, use_half
                    )
            else:
                self._last_objects = []

            self._fps_counter.tick()
            return detections
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            logger.warning("YOLO inference error: %s", exc)
            return []

    @staticmethod
    def _run_object_pass(
        obj_model: Any, frame: np.ndarray, w: int, h: int, use_half: bool
    ) -> List[ObjectDetection]:
        objs: List[ObjectDetection] = []
        try:
            target_classes = list(INTERACTIVE_OBJECT_CLASSES.keys())
            results = obj_model.predict(
                frame,
                classes=target_classes,
                conf=0.35,
                iou=0.45,
                imgsz=480,
                half=use_half,
                verbose=False,
                stream=False,
            )
            names = getattr(obj_model, "names", {})
            for res in results:
                if res.boxes is None:
                    continue
                for box in res.boxes:
                    cid = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = clamp_box(
                        int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]), w, h
                    )
                    lbl = INTERACTIVE_OBJECT_CLASSES.get(cid) or str(names.get(cid, f"Object {cid}")).title()
                    objs.append(ObjectDetection(
                        class_id=cid, label=lbl,
                        x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf
                    ))
        except Exception as exc:
            logger.debug("Object pass skipped: %s", exc)
        return objs

    def get_last_objects(self) -> List[ObjectDetection]:
        return list(self._last_objects)

    def set_confidence(self, value: float) -> None:
        with self._lock:
            self._confidence = max(0.05, min(0.99, float(value)))

    def set_iou(self, value: float) -> None:
        with self._lock:
            self._iou_threshold = max(0.05, min(0.99, float(value)))

    def set_input_size(self, size: int) -> None:
        with self._lock:
            self._input_size = max(160, int(size))

    def set_detection_fps(self, fps: int) -> None:
        with self._lock:
            self._detection_fps = max(1, int(fps))

    def set_device(self, device: str, use_fp16: bool = False) -> None:
        with self._lock:
            self._device_pref = device
            self._use_fp16 = bool(use_fp16)

    def set_object_detection(self, enabled: bool) -> None:
        with self._lock:
            self._object_detection_enabled = bool(enabled)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    def reload_model(self, model_path: str) -> bool:
        with self._lock:
            self._model_path = model_path
            self._model = None
            self._loaded = False
        return self.load_model()

    def get_avg_fps(self) -> float:
        return self._fps_counter.fps

    def get_model_info(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "model": self._model_path,
                "device": self._device,
                "loaded": self._loaded,
                "confidence": self._confidence,
                "iou": self._iou_threshold,
                "detection_fps": self._detection_fps,
                "input_size": self._input_size,
                "fp16": self._use_fp16 and self._device == "cuda",
                "pose_capable": "pose" in self._model_path.lower(),
                "object_model_loaded": self._obj_model is not None,
                "last_error": self._last_error,
            }
