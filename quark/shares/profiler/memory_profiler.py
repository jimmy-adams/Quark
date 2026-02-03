#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import logging
import os
import sys
import time
from typing import Any

from quark.shares.utils.import_utils import _is_package_available

logger = logging.getLogger(__name__)


class MemoryProfileStep:
    """
    Standard memory profiling steps.
    """

    START = "Start"
    MODEL_LOADED = "Model Loaded"

    PRE_PROCESS_START = "Pre-process Start"
    PRE_PROCESS_END = "Pre-process End"

    CALIBRATION_START = "Calibration Start"
    CALIBRATION_END = "Calibration End"

    QUANTIZATION_MATMUL_NBITS_START = "Quantization (MatMulNBits) Start"
    QUANTIZATION_MATMUL_NBITS_END = "Quantization (MatMulNBits) End"

    QUANTIZATION_STATIC_START = "Quantization (Static) Start"
    QUANTIZATION_STATIC_END = "Quantization (Static) End"

    POST_PROCESS_START = "Post-process Start"
    POST_PROCESS_END = "Post-process End"

    FAST_FINETUNE_START = "Fast Finetune Start"
    FAST_FINETUNE_END = "Fast Finetune End"


class MemoryProfiler:
    """
    A singleton class for profiling memory usage during Quark operation.

    This class actions as a singleton to ensure consistent memory tracking
    across different modules without passing the instance around.

    It tracks memory consumption at different steps of the quantization process
    and saves the profiling data to a YAML file. It uses the ``psutil`` library
    to measure the Resident Set Size (RSS) of the current process and its children.

    Enable Profiling:
        Set the environment variable ``QUARK_MEMORY_PROFILING=1`` before running the script.

    Usage:
        >>> from quark.shares.profiler import MemoryProfiler
        >>> profiler = MemoryProfiler(output_path="quark_memory_profile.yaml")
        >>> profiler.start()
        >>> profiler.log_memory(MemoryProfileStep.MODEL_LOADED)
        >>> # ... perform resource-intensive operations ...
        >>> profiler.log_memory(MemoryProfileStep.QUANTIZATION_STATIC_END)
        >>> profiler.stop()

    Output:
        The results are saved to a YAML file (default: ``quark_memory_profile.yaml``).

    YAML File Format:
        .. code-block:: yaml

            total_quantization_time_seconds: 12.3456
            memory_usage:
              - step: "Start"
                timestamp: 1700000000.000
                relative_time_secs: 0.000
                memory_mb: 150.50
                delta_mb: 0.00
              - step: "Model Loaded"
                timestamp: 1700000005.123
                relative_time_secs: 5.123
                memory_mb: 1024.00
                delta_mb: 873.50

    Viewing Results:
        The YAML file is human-readable and can be opened in any text editor.
        For analysis, you can parse the YAML file to plot memory usage over steps.

    Requirements:
        - ``psutil``: Required for fetching memory statistics. If missing, profiling is disabled.
        - ``PyYAML``: Recommended for writing the output file. A fallback manual writer is used if missing.
    """

    _instance = None

    def __new__(cls, *args: Any, **kwargs: Any) -> "MemoryProfiler":
        """
        Implements singleton pattern for MemoryProfiler.

        Ensures only one instance of MemoryProfiler exists throughout the application lifecycle.

        Args:
            cls: The class being instantiated
            *args: Variable length argument list
            **kwargs: Arbitrary keyword arguments

        Returns:
            MemoryProfiler: The singleton instance of MemoryProfiler
        """
        if cls._instance is None:
            cls._instance = super(MemoryProfiler, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, output_path: str = "quark_memory_profile.yaml"):
        """
        Initialize the MemoryProfiler.

        :param output_path: Path to the output YAML file. Defaults to "quark_memory_profile.yaml".
        """
        if getattr(self, "_initialized", False):
            return

        self.enabled = os.environ.get("QUARK_MEMORY_PROFILING", "0") == "1"
        self.output_path = output_path
        self.records: list[dict[str, Any]] = []
        self.start_time: float | None = None
        self.base_memory_kb = 0
        self._has_psutil, _ = _is_package_available("psutil")
        self._process = None
        self._initialized = True

        if self.enabled:
            if self._has_psutil:
                import psutil  # type: ignore

                self._process = psutil.Process(os.getpid())
            else:
                logger.warning("[MemoryProfiler] psutil module not found. Memory profiling will be disabled.")
                self.enabled = False

        if self.can_profile():
            self.base_memory_kb = self.get_current_memory()
            logger.info("[MemoryProfiler] Memory profiling is enabled.")

    def start(self) -> None:
        """
        Start memory profiling.
        Resets records and sets the start time. Logs the initial state as 'Start'.
        Does nothing if profiling is not enabled.
        """
        if not self.enabled:
            return
        # Only reset if we called start deliberately.
        # But if we use singleton, multiple calls to start might reset it.
        # For now, let's assume one main entry point calls start().
        self.records = []
        self.log_memory(MemoryProfileStep.START)

    def stop(self) -> None:
        """
        Stop the memory profiling session and save results to YAML file.

        This method calculates the total time elapsed since start() was called,
        compiles memory usage records, and saves them to the configured output path.
        It also attempts to fetch the peak resident set size (VmHWM) on supported platforms.

        If the profiler is not enabled, this method returns early without performing any action.
        If start_time was never set, it will be set to the current end time.
        """
        if not self.enabled:
            return

        end_time = time.time()
        if self.start_time is None:
            self.start_time = end_time

        total_time = end_time - self.start_time

        data = {"total_quantization_time_seconds": float(f"{total_time:.4f}"), "memory_usage": self.records}

        peak_resident_size = self.get_peak_memory()
        if peak_resident_size != 0:
            data["peak_memory_mb"] = float(f"{peak_resident_size / (1024 * 1024):.2f}")

        self._save_to_yaml(data)

    def log_memory(self, step_name: str) -> None:
        """
        Log the current memory usage with a step name.

        :param step_name: A descriptive name for the current step (e.g. "Model Loaded").
        """
        if not self.can_profile():
            return

        memory_mb = self.get_current_memory()
        if memory_mb == 0:
            return

        timestamp = time.time()
        # Auto-start if not started (e.g. called from a subprocess or without explicit start)
        if self.start_time is None:
            self.start_time = timestamp

        self.records.append(
            {
                "step": step_name,
                "timestamp": timestamp,
                "relative_time_secs": timestamp - self.start_time,
                "memory_mb": float(f"{memory_mb / (1024 * 1024):.2f}"),
                "delta_mb": float(f"{(memory_mb - self.base_memory_kb) / (1024 * 1024):.2f}"),
            }
        )

    def get_current_memory(self) -> int:
        """
        Get the current Resident Set Size (RSS) memory usage in bytes.
        Includes memory from child processes.

        :return: Memory usage in bytes, or 0 if profiling is not possible.
        """
        if not self.can_profile():
            return 0
        try:
            import psutil  # type: ignore

            total_rss = self._process.memory_info().rss  # type: ignore
            children = self._process.children(recursive=True)  # type: ignore
            for child in children:
                try:
                    total_rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            # RSS in bytes
            return total_rss
        except Exception as e:
            logger.warning(f"[MemoryProfiler] Failed to get current memory info: {e}")
            return 0

    def get_peak_memory(self) -> int:
        """
        Try to find platform specific peak memory usage for parent process.

        :return: Peak memory in bytes.
        """
        try:
            if sys.platform == "linux":
                # peak resident size in KB
                with open(f"/proc/{os.getpid()}/status") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            # Format: VmHWM:    1234 kB
                            vmhwm_kb = int(line.split()[1])
                            peak_resident_size = vmhwm_kb * 1024  # convert to bytes
                            break
            elif sys.platform == "win32" and self._process:
                # peak_wset is in bytes
                peak_resident_size = self._process.memory_info().peak_wset
            else:
                logger.info("[MemoryProfiler] Peak memory retrieval not supported on this platform.")
                peak_resident_size = 0
            return peak_resident_size
        except Exception as e:
            logger.warning(f"[MemoryProfiler] Failed to get VmHWM/peak memory: {e}")
            return 0

    def can_profile(self) -> bool:
        """
        Check if profiling is possible (enabled and psutil available).

        :return: True if profiling is possible, False otherwise.
        """
        return self.enabled and self._has_psutil and self._process is not None

    def _save_to_yaml(self, data: dict[str, Any]) -> None:
        """
        Save the profiling data to the output YAML file.
        Uses PyYAML if available, otherwise falls back to manual string formatting.

        :param data: The dictionary containing profiling results.
        """
        try:
            import yaml  # type: ignore

            with open(self.output_path, "w") as f:
                yaml.dump(data, f, sort_keys=False)
        except ImportError:
            # Fallback for simple structure if yaml is not installed
            try:
                with open(self.output_path, "w") as f:
                    f.write(f"total_quantization_time_seconds: {data['total_quantization_time_seconds']}\n")
                    if "peak_memory_mb" in data:
                        f.write(f"peak_memory_mb: {data['peak_memory_mb']}\n")
                    f.write("memory_usage:\n")
                    for record in data["memory_usage"]:
                        f.write(f'  - step: "{record["step"]}"\n')
                        f.write(f"    timestamp: {record['timestamp']}\n")
                        f.write(f"    relative_time_secs: {record['relative_time_secs']}\n")
                        f.write(f"    memory_mb: {record['memory_mb']}\n")
            except Exception as e:
                logger.error(f"[MemoryProfiler] Failed to save to file manually: {e}")
        except Exception as e:
            logger.error(f"[MemoryProfiler] Failed to save profile: {e}")
        else:
            logger.info(f"[MemoryProfiler] Memory usage profile saved to {self.output_path}")
