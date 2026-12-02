# -*- coding: utf-8 -*-
"""
VISION HUD — Offline AI Object & Cursor Inspector
===================================================
Asynchronously inspects the region under the user's mouse cursor (or a
person's held-item crop) completely offline using:
  1. TorchVision MobileNetV3-Large (1,000 ImageNet classes — runs 100% locally)
  2. Optional Localhost Ollama Vision Model (127.0.0.1:11434) when enabled
     by the user for detailed object/brand/model descriptions offline.

Never sends any frame outside the local machine.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

try:
    import cv2
    import numpy as np
    _HAS_CV_NP = True
except ImportError:
    cv2 = None  # type: ignore
    np = None  # type: ignore
    _HAS_CV_NP = False

if TYPE_CHECKING:
    import numpy as np  # noqa: F811

logger = logging.getLogger("vision_hud.offline_inspector")


@dataclass
class InspectionResult:
    """Result returned by the offline cursor/object inspector."""
    label: str = "Scanning..."
    confidence: float = 0.0
    detail: str = ""
    cursor_x: int = 0
    cursor_y: int = 0
    source_engine: str = "TorchVision"
    timestamp: float = field(default_factory=time.perf_counter)


class OfflineInspector:
    """Background worker that classifies ROI crops under the cursor or in hand."""

    def __init__(
        self,
        enabled: bool = True,
        vlm_enabled: bool = False,
        vlm_model: str = "llava",
    ) -> None:
        self._enabled = bool(enabled)
        self._vlm_enabled = bool(vlm_enabled)
        self._vlm_model = str(vlm_model or "llava")

        self._lock = threading.Lock()
        self._queue: Queue[Optional[Tuple[np.ndarray, int, int, str]]] = Queue(maxsize=2)
        self._latest: Optional[InspectionResult] = None

        self._model: Any = None
        self._preprocess: Any = None
        self._categories: List[str] = []
        self._model_ready: bool = False
        self._model_failed: bool = False

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._last_submit_time = 0.0

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop, name="OfflineInspector", daemon=True
        )
        self._thread.start()
        logger.info("OfflineInspector worker started.")

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        logger.info("OfflineInspector stopped.")

    def configure(self, enabled: bool, vlm_enabled: bool, vlm_model: str) -> None:
        with self._lock:
            self._enabled = bool(enabled)
            self._vlm_enabled = bool(vlm_enabled)
            self._vlm_model = str(vlm_model or "llava")
            if not self._enabled:
                self._latest = None

    def submit_cursor_crop(
        self,
        frame: np.ndarray,
        rel_x: int,
        rel_y: int,
        screen_x: int,
        screen_y: int,
        yolo_hint: str = "",
        crop_radius: int = 110,
    ) -> None:
        """Submit a square ROI around (rel_x, rel_y) at most ~2 times/sec."""
        if not self._enabled or not self._running or not _HAS_CV_NP or frame is None:
            return
        now = time.perf_counter()
        if now - self._last_submit_time < 0.55:
            return
        self._last_submit_time = now

        fh, fw = frame.shape[:2]
        if not (0 <= rel_x < fw and 0 <= rel_y < fh):
            return

        x1 = max(0, rel_x - crop_radius)
        y1 = max(0, rel_y - crop_radius)
        x2 = min(fw, rel_x + crop_radius)
        y2 = min(fh, rel_y + crop_radius)
        if x2 - x1 < 32 or y2 - y1 < 32:
            return

        roi = frame[y1:y2, x1:x2].copy()
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except Empty:
                pass
        try:
            self._queue.put_nowait((roi, screen_x, screen_y, yolo_hint))
        except Exception:
            pass

    def get_latest(self) -> Optional[InspectionResult]:
        with self._lock:
            return self._latest

    def _ensure_torchvision_model(self) -> bool:
        if self._model_ready:
            return True
        if self._model_failed:
            return False
        try:
            import torch
            from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

            weights = MobileNet_V3_Small_Weights.DEFAULT
            model = mobilenet_v3_small(weights=weights)
            model.eval()
            if torch.cuda.is_available():
                model.to("cuda")
            self._model = model
            self._preprocess = weights.transforms()
            self._categories = list(weights.meta.get("categories", []))
            self._model_ready = True
            logger.info("Offline MobileNetV3 ImageNet classifier ready (%d classes).", len(self._categories))
            return True
        except Exception as exc:
            self._model_failed = True
            logger.warning("Offline TorchVision classifier unavailable (%s). Using YOLO hints only.", exc)
            return False

    def _classify_torchvision(self, roi_bgr: np.ndarray) -> Tuple[str, float]:
        if not self._ensure_torchvision_model():
            return "", 0.0
        try:
            import torch
            from PIL import Image

            rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensor = self._preprocess(pil_img).unsqueeze(0)
            if torch.cuda.is_available():
                tensor = tensor.to("cuda")
            with torch.no_grad():
                logits = self._model(tensor)
                probs = torch.softmax(logits[0], dim=0)
                top_conf, top_idx = torch.max(probs, dim=0)
            idx = int(top_idx.item())
            conf = float(top_conf.item())
            lbl = self._categories[idx] if idx < len(self._categories) else f"Class #{idx}"
            return lbl.replace("_", " ").title(), conf
        except Exception as exc:
            logger.debug("TorchVision classification error: %s", exc)
            return "", 0.0

    def _query_local_ollama(self, roi_bgr: np.ndarray) -> str:
        """Query strictly localhost Ollama VLM (127.0.0.1:11434) if running."""
        if not self._vlm_enabled:
            return ""
        try:
            ok, buf = cv2.imencode(".jpg", roi_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return ""
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            payload = json.dumps({
                "model": self._vlm_model,
                "prompt": (
                    "Identify the main object or item in this crop concisely in 3 to 7 words "
                    "(including brand/type if clearly visible, otherwise exact object type)."
                ),
                "images": [b64],
                "stream": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("response", "")).strip()[:80]
        except Exception:
            return ""

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except Empty:
                continue
            if item is None:
                break
            roi_bgr, sx, sy, yolo_hint = item
            try:
                lbl, conf = self._classify_torchvision(roi_bgr)
                vlm_detail = self._query_local_ollama(roi_bgr)

                if yolo_hint and conf < 0.35:
                    final_lbl = yolo_hint
                    final_conf = 0.75
                elif lbl:
                    final_lbl = lbl
                    final_conf = conf
                elif yolo_hint:
                    final_lbl = yolo_hint
                    final_conf = 0.75
                else:
                    final_lbl = "Unidentified Surface"
                    final_conf = 0.0

                engine = "Local Ollama VLM" if vlm_detail else (
                    "YOLO + MobileNetV3" if lbl else "YOLO Multi-Class"
                )
                res = InspectionResult(
                    label=final_lbl,
                    confidence=final_conf,
                    detail=vlm_detail or (f"YOLO: {yolo_hint}" if yolo_hint else ""),
                    cursor_x=sx,
                    cursor_y=sy,
                    source_engine=engine,
                )
                with self._lock:
                    self._latest = res
            except Exception as exc:
                logger.debug("Inspector worker error: %s", exc)
        self._running = False
