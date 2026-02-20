#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import logging
import os
import time
from typing import Any

from quark.common.utils.import_utils import _is_package_available

from .metrics import (
    CheckpointMetric,
    DeltaMbMetric,
    MemoryMbMetric,
    MetricContext,
    PeakMemoryMetric,
    RelativeTimeMetric,
    StepNameMetric,
    SummaryMetric,
    TimestampMetric,
    TotalTimeMetric,
)

logger = logging.getLogger(__name__)


class ProfileStep:
    """
    Standard profiling steps.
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


class GlobalProfiler:
    """
    A singleton class for profiling Quark operation.

    This class acts as a singleton to ensure consistent tracking
    across different modules without passing the instance around.

    It tracks metrics at different steps of the quantization process
    and saves the profiling data to a YAML file. It uses the ``psutil`` library
    to measure the Resident Set Size (RSS) of the current process and its children.

    The profiler uses an extensible metric system. Default metrics are registered
    automatically, but users can add custom metrics by extending ``SummaryMetric``
    or ``CheckpointMetric`` and calling ``register_metric()`` before ``start()``.

    Enable Profiling:
        Set the environment variable ``QUARK_PROFILING=1`` before running the script.

    Usage:
        >>> from quark.common.profiler import Profiler, ProfileStep
        >>> profiler = Profiler(output_path="quark_profile.yaml")
        >>> profiler.start()
        >>> profiler.checkpoint(ProfileStep.MODEL_LOADED)
        >>> # ... perform resource-intensive operations ...
        >>> profiler.checkpoint(ProfileStep.QUANTIZATION_STATIC_END)
        >>> profiler.stop()

    Output:
        The results are saved to a YAML file (default: ``quark_profile.yaml``).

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

    def __new__(cls, *args: Any, **kwargs: Any) -> "GlobalProfiler":
        """
        Implements singleton pattern for Profiler.

        Ensures only one instance of Profiler exists throughout the application lifecycle.

        Args:
            cls: The class being instantiated
            *args: Variable length argument list
            **kwargs: Arbitrary keyword arguments

        Returns:
            Profiler: The singleton instance of Profiler
        """
        if cls._instance is None:
            cls._instance = super(GlobalProfiler, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, output_path: str = "quark_profile.yaml"):
        """
        Initialize the Profiler.

        Default metrics are automatically registered. Custom metrics can be added
        via ``register_metric()`` before calling ``start()``.

        :param output_path: Path to the output YAML file. Defaults to "quark_profile.yaml".
        """
        if getattr(self, "_initialized", False):
            return

        self.enabled = os.environ.get("QUARK_PROFILING", "0") == "1"
        self.output_path = output_path
        self.records: list[dict[str, Any]] = []
        self.start_time: float | None = None
        self.base_memory: int = 0
        self._has_psutil, _ = _is_package_available("psutil")
        self._process = None
        self._initialized = True

        # Register default metrics
        self.summary_metrics: list[SummaryMetric] = []
        self.checkpoint_metrics: list[CheckpointMetric] = []
        self._register_default_metrics()

        if self.enabled:
            if self._has_psutil:
                import psutil  # type: ignore

                self._process = psutil.Process(os.getpid())
            else:
                logger.warning("[Profiler] psutil module not found. Memory profiling will be disabled.")
                self.enabled = False

        if self.can_profile():
            self.base_memory = self._get_current_memory()
            logger.info("[Profiler] Memory profiling is enabled.")

    def _register_default_metrics(self) -> None:
        """Register the default built-in metrics."""
        # Summary metrics (collected at stop())
        self.summary_metrics = [
            TotalTimeMetric(),
            PeakMemoryMetric(),
        ]

        # Checkpoint metrics (collected at each checkpoint())
        self.checkpoint_metrics = [
            StepNameMetric(),
            TimestampMetric(),
            RelativeTimeMetric(),
            MemoryMbMetric(),
            DeltaMbMetric(),
        ]

    def register_metric(self, metric: SummaryMetric | CheckpointMetric) -> None:
        """
        Register a custom metric to be collected during profiling.

        Call this method before ``start()`` to add custom metrics.

        :param metric: A metric instance extending SummaryMetric or CheckpointMetric.
        :raises TypeError: If the metric is not a SummaryMetric or CheckpointMetric.

        Example:
            >>> class GpuMemoryMetric(CheckpointMetric):
            ...     @property
            ...     def name(self) -> str:
            ...         return "gpu_memory_mb"
            ...     def get_definition(self) -> str:
            ...         return "GPU memory usage in MB."
            ...     def collect(self, context: MetricContext) -> float | None:
            ...         # Custom collection logic
            ...         return None
            >>> profiler = Profiler()
            >>> profiler.register_metric(GpuMemoryMetric())
            >>> profiler.start()
        """
        if isinstance(metric, SummaryMetric):
            self.summary_metrics.append(metric)
        elif isinstance(metric, CheckpointMetric):
            self.checkpoint_metrics.append(metric)
        else:
            raise TypeError(f"Metric must be a SummaryMetric or CheckpointMetric, got {type(metric).__name__}")

    def start(self) -> None:
        """
        Start profiling.

        Resets records and sets the start time. Logs the initial state as 'Start'.
        Does nothing if profiling is not enabled.
        """
        if not self.enabled:
            return
        # Only reset if we called start deliberately.
        # But if we use singleton, multiple calls to start might reset it.
        # For now, let's assume one main entry point calls start().
        self.records = []
        self.checkpoint(ProfileStep.START)

    def stop(self) -> None:
        """
        Stop the profiling session and save results to YAML file.

        This method collects all summary metrics, compiles memory usage records,
        and saves them to the configured output path.

        If the profiler is not enabled, this method returns early without performing any action.
        If start_time was never set, it will be set to the current end time.
        """
        if not self.enabled:
            return

        end_time = time.time()
        if self.start_time is None:
            self.start_time = end_time

        # Build context for summary metrics
        context = MetricContext(
            start_time=self.start_time,
            end_time=end_time,
            base_memory=self.base_memory,
            process=self._process,
        )

        # Collect summary metrics
        data: dict[str, Any] = {}
        for metric in self.summary_metrics:
            value = metric.collect(context)
            if value is not None:
                data[metric.name] = value

        # Add checkpoint records
        data["memory_usage"] = self.records

        self._save_to_yaml(data)

    def checkpoint(self, step_name: str) -> None:
        """
        Record a profiling checkpoint with the given step name.

        Collects all registered checkpoint metrics and stores them as a record.

        :param step_name: A descriptive name for the current step (e.g. "Model Loaded").
        """
        if not self.can_profile():
            return

        current_memory = self._get_current_memory()
        if current_memory == 0:
            return

        current_time = time.time()
        # Auto-start if not started (e.g. called from a subprocess or without explicit start)
        if self.start_time is None:
            self.start_time = current_time

        # Build context for checkpoint metrics
        context = MetricContext(
            start_time=self.start_time,
            base_memory=self.base_memory,
            process=self._process,
            step_name=step_name,
            current_time=current_time,
            current_memory=current_memory,
        )

        # Collect all checkpoint metrics
        record: dict[str, Any] = {}
        for metric in self.checkpoint_metrics:
            value = metric.collect(context)
            if value is not None:
                record[metric.name] = value

        self.records.append(record)

    def _get_current_memory(self) -> int:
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
            logger.warning(f"[Profiler] Failed to get current memory info: {e}")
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
                self._write_metric_definitions(f)
        except ImportError:
            # Fallback for simple structure if yaml is not installed
            try:
                with open(self.output_path, "w") as f:
                    # Write summary metrics
                    for summary_metric in self.summary_metrics:
                        if summary_metric.name in data:
                            f.write(f"{summary_metric.name}: {data[summary_metric.name]}\n")

                    # Write checkpoint records
                    f.write("memory_usage:\n")
                    for record in data["memory_usage"]:
                        first = True
                        for checkpoint_metric in self.checkpoint_metrics:
                            if checkpoint_metric.name in record:
                                prefix = "  - " if first else "    "
                                value = record[checkpoint_metric.name]
                                if isinstance(value, str):
                                    f.write(f'{prefix}{checkpoint_metric.name}: "{value}"\n')
                                else:
                                    f.write(f"{prefix}{checkpoint_metric.name}: {value}\n")
                                first = False

                    self._write_metric_definitions(f)
            except Exception as e:
                logger.error(f"[Profiler] Failed to save to file manually: {e}")
        except Exception as e:
            logger.error(f"[Profiler] Failed to save profile: {e}")
        else:
            logger.info(f"[Profiler] Memory usage profile saved to {self.output_path}")

    def _write_metric_definitions(self, f: Any) -> None:
        """
        Write metric definitions as YAML comments at the end of the file.

        Collects definitions from all registered metrics.

        :param f: File handle to write to.
        """
        lines = [
            "",
            "# ==============================================================================",
            "# METRIC DEFINITIONS",
            "# ==============================================================================",
            "#",
            "# Summary metrics (top-level):",
            "# ----------------------------",
        ]

        # Add summary metric definitions
        for metric in self.summary_metrics:
            lines.append(f"# {metric.name}:")
            for line in metric.get_definition().split("\n"):
                lines.append(f"#     {line}")
            lines.append("#")

        lines.append("# Checkpoint metrics (within memory_usage):")
        lines.append("# -----------------------------------------")

        # Add checkpoint metric definitions
        for metric in self.checkpoint_metrics:
            lines.append(f"# {metric.name}:")
            for line in metric.get_definition().split("\n"):
                lines.append(f"#     {line}")
            lines.append("#")

        lines.append("# ==============================================================================")
        lines.append("")

        f.write("\n".join(lines))
