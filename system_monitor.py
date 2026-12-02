"""
system_monitor.py
=================
Real-time system resource monitoring for VISION-HUD.

Provides CPU, RAM and GPU statistics collected on a background thread.
Never returns synthetic / fake data – unavailable metrics are reported as
None or the sentinel string "GPU DATA UNAVAILABLE".
"""

from __future__ import annotations

import collections
import logging
import os
import threading
import time
from typing import Optional

import psutil

# ---------------------------------------------------------------------------
# Optional GPU back-ends
# ---------------------------------------------------------------------------
try:
    import pynvml  # type: ignore
    _PYNVML_AVAILABLE = True
except ImportError:
    _PYNVML_AVAILABLE = False

try:
    import torch  # type: ignore
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

class SystemStats:
    """Snapshot of system resource usage at a single point in time.

    Uses ``__slots__`` for compact, attribute-access-only storage.

    Attributes
    ----------
    cpu_percent:
        Overall CPU utilisation, 0–100 %.
    ram_percent:
        RAM utilisation, 0–100 %.
    ram_used_mb:
        RAM currently in use, in MiB.
    ram_total_mb:
        Total installed RAM, in MiB.
    gpu_available:
        ``True`` when at least one GPU back-end is active.
    gpu_name:
        GPU device name string, or ``"GPU DATA UNAVAILABLE"`` when absent.
    gpu_memory_used_mb:
        GPU VRAM currently allocated, in MiB, or ``None``.
    gpu_memory_total_mb:
        Total GPU VRAM, in MiB, or ``None``.
    gpu_utilization:
        GPU compute utilisation 0–100 %, or ``None``.
    app_memory_mb:
        RSS of the current process, in MiB.
    timestamp:
        Unix timestamp (``time.time()``) when this snapshot was taken.
    """

    __slots__ = [
        "cpu_percent",
        "ram_percent",
        "ram_used_mb",
        "ram_total_mb",
        "gpu_available",
        "gpu_name",
        "gpu_memory_used_mb",
        "gpu_memory_total_mb",
        "gpu_utilization",
        "app_memory_mb",
        "timestamp",
    ]

    def __init__(
        self,
        cpu_percent: float,
        ram_percent: float,
        ram_used_mb: float,
        ram_total_mb: float,
        gpu_available: bool,
        gpu_name: str,
        gpu_memory_used_mb: Optional[float],
        gpu_memory_total_mb: Optional[float],
        gpu_utilization: Optional[float],
        app_memory_mb: float,
        timestamp: float,
    ) -> None:
        self.cpu_percent = cpu_percent
        self.ram_percent = ram_percent
        self.ram_used_mb = ram_used_mb
        self.ram_total_mb = ram_total_mb
        self.gpu_available = gpu_available
        self.gpu_name = gpu_name
        self.gpu_memory_used_mb = gpu_memory_used_mb
        self.gpu_memory_total_mb = gpu_memory_total_mb
        self.gpu_utilization = gpu_utilization
        self.app_memory_mb = app_memory_mb
        self.timestamp = timestamp

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"SystemStats(cpu={self.cpu_percent:.1f}%, "
            f"ram={self.ram_percent:.1f}%, "
            f"gpu_available={self.gpu_available}, "
            f"ts={self.timestamp:.2f})"
        )


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------

class SystemMonitor:
    """Background thread that periodically samples system resource usage.

    Parameters
    ----------
    update_interval:
        Seconds between successive sampling iterations (default ``1.0``).

    Usage
    -----
    ::

        monitor = SystemMonitor(update_interval=1.0)
        monitor.start()

        stats = monitor.get_stats()          # Optional[SystemStats]
        formatted = monitor.get_formatted_stats()  # human-readable dict

        monitor.stop()
    """

    def __init__(self, update_interval: float = 1.0) -> None:
        self._update_interval: float = update_interval
        self._running: threading.Event = threading.Event()
        self._thread: threading.Thread = threading.Thread(
            target=self._update_loop,
            name="SystemMonitorThread",
            daemon=True,
        )
        self._lock: threading.Lock = threading.Lock()
        self._latest_stats: Optional[SystemStats] = None

        # GPU state – resolved once at construction time
        self._nvml_initialized: bool = False
        self._gpu_available: bool = self._init_gpu()

        # psutil handle for the current process
        self._process: psutil.Process = psutil.Process(os.getpid())

        # Rolling performance samples
        self._fps_samples: collections.deque[float] = collections.deque(maxlen=60)
        self._detection_latencies: collections.deque[float] = collections.deque(maxlen=60)

        logger.debug(
            "SystemMonitor created (interval=%.2fs, gpu_available=%s)",
            update_interval,
            self._gpu_available,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background sampling thread.

        Safe to call only once; subsequent calls are ignored.
        """
        if self._thread.is_alive():
            logger.warning("SystemMonitor.start() called but thread is already running.")
            return
        self._running.set()
        self._thread.start()
        logger.info("SystemMonitor started.")

    def stop(self) -> None:
        """Signal the background thread to stop and wait for it to finish."""
        self._running.clear()
        if self._thread.is_alive():
            self._thread.join(timeout=self._update_interval + 2.0)
            if self._thread.is_alive():
                logger.warning("SystemMonitor background thread did not exit cleanly.")
        if self._nvml_initialized and _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_initialized = False
        logger.info("SystemMonitor stopped.")

    # ------------------------------------------------------------------
    # Stats access
    # ------------------------------------------------------------------

    def get_stats(self) -> Optional[SystemStats]:
        """Return the most recent :class:`SystemStats` snapshot, thread-safely.

        Returns ``None`` until the first sample has been collected.
        """
        with self._lock:
            return self._latest_stats

    # ------------------------------------------------------------------
    # Performance sample recorders
    # ------------------------------------------------------------------

    def record_fps(self, fps: float) -> None:
        """Add an FPS measurement to the rolling window.

        Parameters
        ----------
        fps:
            Frames-per-second value to record.
        """
        self._fps_samples.append(fps)

    def record_detection_latency(self, ms: float) -> None:
        """Add a detection-latency measurement to the rolling window.

        Parameters
        ----------
        ms:
            Detection latency in milliseconds.
        """
        self._detection_latencies.append(ms)

    def get_average_fps(self) -> float:
        """Return the mean FPS across all stored samples.

        Returns ``0.0`` when no samples have been recorded yet.
        """
        samples = list(self._fps_samples)
        if not samples:
            return 0.0
        return sum(samples) / len(samples)

    def get_average_latency(self) -> float:
        """Return the mean detection latency (ms) across all stored samples.

        Returns ``0.0`` when no samples have been recorded yet.
        """
        samples = list(self._detection_latencies)
        if not samples:
            return 0.0
        return sum(samples) / len(samples)

    # ------------------------------------------------------------------
    # GPU initialisation
    # ------------------------------------------------------------------

    def _init_gpu(self) -> bool:
        """Attempt to initialise available GPU back-ends.

        Tries pynvml first (NVIDIA Management Library), then PyTorch CUDA.

        Returns
        -------
        bool
            ``True`` when at least one GPU back-end is successfully initialised.
        """
        if _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._nvml_initialized = True
                device_count = pynvml.nvmlDeviceGetCount()
                logger.info("pynvml initialised – %d GPU(s) detected.", device_count)
                return True
            except Exception as exc:
                logger.debug("pynvml.nvmlInit() failed: %s", exc)

        if _TORCH_AVAILABLE:
            try:
                if torch.cuda.is_available():
                    logger.info(
                        "torch.cuda available – device: %s",
                        torch.cuda.get_device_name(0),
                    )
                    return True
            except Exception as exc:
                logger.debug("torch.cuda check failed: %s", exc)

        logger.info("No GPU back-end available; GPU stats will be unavailable.")
        return False

    # ------------------------------------------------------------------
    # Background loop
    # ------------------------------------------------------------------

    def _update_loop(self) -> None:
        """Main sampling loop executed on the background daemon thread."""
        logger.debug("SystemMonitor update loop started.")
        while self._running.is_set():
            try:
                stats = self._collect_stats()
                with self._lock:
                    self._latest_stats = stats
            except Exception as exc:
                logger.error("Error collecting system stats: %s", exc, exc_info=True)
            time.sleep(self._update_interval)
        logger.debug("SystemMonitor update loop exited.")

    # ------------------------------------------------------------------
    # Stat collection helpers
    # ------------------------------------------------------------------

    def _collect_stats(self) -> SystemStats:
        """Collect a single :class:`SystemStats` snapshot.

        Uses ``psutil.cpu_percent(interval=None)`` for a non-blocking CPU
        reading (relies on the OS-level accumulator between calls).

        Returns
        -------
        SystemStats
            Fully populated snapshot; GPU fields may be ``None`` when no
            GPU back-end is active.
        """
        # --- CPU ---
        cpu_percent: float = psutil.cpu_percent(interval=None)

        # --- RAM ---
        vm = psutil.virtual_memory()
        ram_percent: float = vm.percent
        ram_used_mb: float = vm.used / 1024 / 1024
        ram_total_mb: float = vm.total / 1024 / 1024

        # --- Process memory ---
        try:
            app_memory_mb: float = self._process.memory_info().rss / 1024 / 1024
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            logger.warning("Could not read process memory: %s", exc)
            app_memory_mb = 0.0

        # --- GPU ---
        gpu_data = self._get_gpu_stats()

        return SystemStats(
            cpu_percent=cpu_percent,
            ram_percent=ram_percent,
            ram_used_mb=ram_used_mb,
            ram_total_mb=ram_total_mb,
            gpu_available=gpu_data.get("available", False),
            gpu_name=gpu_data.get("name", "GPU DATA UNAVAILABLE"),
            gpu_memory_used_mb=gpu_data.get("memory_used_mb"),
            gpu_memory_total_mb=gpu_data.get("memory_total_mb"),
            gpu_utilization=gpu_data.get("utilization"),
            app_memory_mb=app_memory_mb,
            timestamp=time.time(),
        )

    def _get_gpu_stats(self) -> dict:
        """Collect GPU statistics from the best available back-end.

        Priority order: **pynvml** (most complete) → **torch.cuda**
        (memory only) → sentinel dict (no GPU).

        Only real, hardware-reported values are returned.  No synthetic
        percentages or placeholder numbers are ever inserted.

        Returns
        -------
        dict
            Keys present when a back-end is active:

            - ``available`` (bool)
            - ``name`` (str)
            - ``memory_used_mb`` (float | None)
            - ``memory_total_mb`` (float | None)
            - ``utilization`` (float | None) – compute %, pynvml only
        """
        # ---- pynvml path ----
        if self._nvml_initialized and _PYNVML_AVAILABLE:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                name: str = pynvml.nvmlDeviceGetName(handle)
                # nvmlDeviceGetName may return bytes in older versions
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                return {
                    "available": True,
                    "name": name,
                    "memory_used_mb": mem_info.used / 1024 / 1024,
                    "memory_total_mb": mem_info.total / 1024 / 1024,
                    "utilization": float(util.gpu),
                }
            except Exception as exc:
                logger.warning("pynvml GPU stats retrieval failed: %s", exc)

        # ---- torch.cuda path ----
        if _TORCH_AVAILABLE:
            try:
                if torch.cuda.is_available():
                    device = torch.cuda.current_device()
                    allocated_mb = torch.cuda.memory_allocated(device) / 1024 / 1024
                    # torch reports reserved (cached) as the closest analogue to
                    # total VRAM in use; actual device total requires pynvml.
                    reserved_mb = torch.cuda.memory_reserved(device) / 1024 / 1024
                    device_name = torch.cuda.get_device_name(device)
                    props = torch.cuda.get_device_properties(device)
                    total_mb = props.total_memory / 1024 / 1024
                    return {
                        "available": True,
                        "name": device_name,
                        "memory_used_mb": allocated_mb,
                        "memory_total_mb": total_mb,
                        # torch does not expose a compute-utilisation percentage
                        "utilization": None,
                    }
            except Exception as exc:
                logger.warning("torch.cuda GPU stats retrieval failed: %s", exc)

        # ---- no GPU available ----
        return {
            "available": False,
            "name": "GPU DATA UNAVAILABLE",
            "memory_used_mb": None,
            "memory_total_mb": None,
            "utilization": None,
        }

    # ------------------------------------------------------------------
    # Formatted output
    # ------------------------------------------------------------------

    def get_formatted_stats(self) -> dict:
        """Return a human-readable dictionary of the latest stats for display.

        All numeric values are pre-formatted as strings.  Missing GPU data is
        represented as ``"N/A"``.

        Returns
        -------
        dict
            Example::

                {
                    "cpu":        "45.2%",
                    "ram":        "8.1 GB / 16.0 GB (50.6%)",
                    "gpu_name":   "NVIDIA GeForce RTX 3080",
                    "gpu_memory": "4096.0 MB / 10240.0 MB",
                    "gpu_util":   "67.0%",
                    "app_memory": "156.3 MB",
                    "fps":        "29.8",
                    "latency_ms": "12.4",
                    "timestamp":  "1700000000.00",
                }

            Returns ``{"error": "No stats available yet"}`` when sampling has
            not yet completed at least one cycle.
        """
        stats = self.get_stats()
        if stats is None:
            return {"error": "No stats available yet"}

        # CPU
        cpu_str = f"{stats.cpu_percent:.1f}%"

        # RAM  (convert MiB → GiB for display)
        ram_used_gb = stats.ram_used_mb / 1024
        ram_total_gb = stats.ram_total_mb / 1024
        ram_str = (
            f"{ram_used_gb:.1f} GB / {ram_total_gb:.1f} GB ({stats.ram_percent:.1f}%)"
        )

        # GPU
        if stats.gpu_available:
            gpu_name = stats.gpu_name
            if stats.gpu_memory_used_mb is not None and stats.gpu_memory_total_mb is not None:
                gpu_memory_str = (
                    f"{stats.gpu_memory_used_mb:.1f} MB / {stats.gpu_memory_total_mb:.1f} MB"
                )
            else:
                gpu_memory_str = "N/A"
            gpu_util_str = (
                f"{stats.gpu_utilization:.1f}%"
                if stats.gpu_utilization is not None
                else "N/A"
            )
        else:
            gpu_name = "N/A"
            gpu_memory_str = "N/A"
            gpu_util_str = "N/A"

        # App memory
        app_mem_str = f"{stats.app_memory_mb:.1f} MB"

        # Rolling averages
        avg_fps = self.get_average_fps()
        avg_latency = self.get_average_latency()

        return {
            "cpu": cpu_str,
            "ram": ram_str,
            "gpu_name": gpu_name,
            "gpu_memory": gpu_memory_str,
            "gpu_util": gpu_util_str,
            "app_memory": app_mem_str,
            "fps": f"{avg_fps:.1f}",
            "latency_ms": f"{avg_latency:.1f}",
            "timestamp": f"{stats.timestamp:.2f}",
        }
