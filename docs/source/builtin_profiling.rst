Built-in Profiling
==================

Overview
--------

Quark includes a built-in profiler that allows users to track, among other things, CPU memory usage (RSS) during the quantization process. This feature helps identify memory bottlenecks and understand the resource consumption of different quantization steps.

Unlike external tools that sample memory periodically, this built-in profiler is integrated into the Quark codebase and records memory usage at specific execution steps (e.g., "Start", "Model Loaded", "Quantization Finished"), providing a more context-aware view of memory consumption.

The profiler uses an extensible metric system. Default metrics are registered automatically, but users can add custom metrics by extending the ``SummaryMetric`` or ``CheckpointMetric`` base classes.

Enabling the Profiler
---------------------

To enable the profiler, simply set the environment variable ``QUARK_PROFILING`` to ``1`` before running your quantization script.

.. code-block:: bash

    export QUARK_PROFILING=1

or in Python:

.. code-block:: python

    import os
    os.environ["QUARK_PROFILING"] = "1"

Usage in Code
-------------

The ``Profiler`` class is a singleton that can be accessed from anywhere in the code. Ideally, it is used internally by Quark, but users can also instrument their own scripts.

.. code-block:: python

    from quark.shares.profiler import Profiler, ProfileStep

    # Initialize (singleton)
    profiler = Profiler(output_path="my_profile.yaml")

    # Explicit start (optional if auto-start is triggered by checkpoint)
    profiler.start()

    # Record checkpoints at specific steps
    profiler.checkpoint(ProfileStep.PRE_PROCESS_START)
    # ... pre-process ...
    profiler.checkpoint(ProfileStep.PRE_PROCESS_END)

    # Stop and save results
    profiler.stop()

ProfileStep Constants
---------------------

The ``ProfileStep`` class defines standard constants for profiling steps. These constants ensure consistency across different quantization stages.

* ``ProfileStep.START``: "Start"
* ``ProfileStep.MODEL_LOADED``: "Model Loaded"
* ``ProfileStep.PRE_PROCESS_START``: "Pre-process Start"
* ``ProfileStep.PRE_PROCESS_END``: "Pre-process End"
* ``ProfileStep.CALIBRATION_START``: "Calibration Start"
* ``ProfileStep.CALIBRATION_END``: "Calibration End"
* ``ProfileStep.QUANTIZATION_MATMUL_NBITS_START``: "Quantization (MatMulNBits) Start"
* ``ProfileStep.QUANTIZATION_MATMUL_NBITS_END``: "Quantization (MatMulNBits) End"
* ``ProfileStep.QUANTIZATION_STATIC_START``: "Quantization (Static) Start"
* ``ProfileStep.QUANTIZATION_STATIC_END``: "Quantization (Static) End"
* ``ProfileStep.POST_PROCESS_START``: "Post-process Start"
* ``ProfileStep.POST_PROCESS_END``: "Post-process End"
* ``ProfileStep.FAST_FINETUNE_START``: "Fast Finetune Start"
* ``ProfileStep.FAST_FINETUNE_END``: "Fast Finetune End"

Results
-------

The profiling results are saved to a YAML file (default: ``quark_profile.yaml``). The file contains the total time and a list of records for each checkpoint.

Example Output:

.. code-block:: yaml

    total_quantization_time_seconds: 45.20
    memory_usage:
      - step: "Pre-process Start"
        timestamp: 1678886400.123
        relative_time_secs: 0.000
        memory_mb: 150.5
        delta_mb: 0.0
      - step: "Pre-process End"
        timestamp: 1678886405.456
        relative_time_secs: 5.333
        memory_mb: 2048.0
        delta_mb: 1897.5

Output Format Details
~~~~~~~~~~~~~~~~~~~~~

The YAML output file consists of global statistics and a detailed log of memory events.

**Summary Metrics (top-level):**

* ``total_quantization_time_seconds``: The total duration (in seconds) from the start to the stop of the profiler.
* ``peak_memory_mb``: The maximum Resident Set Size (RSS) memory reached by the process during the profiled session. This provides an upper bound on memory consumption.

**Checkpoint Metrics (within ``memory_usage``):**

This list contains snapshots recorded at each ``checkpoint()`` call.

* ``step``: A descriptive string label for the quantization step or event (e.g., "Start", "Calibrate Method").
* ``timestamp``: The absolute system timestamp (Unix epoch) of the event.
* ``relative_time_secs``: Time in seconds elapsed since the profiler started. Use this to analyze the timing of sequential steps.
* ``memory_mb``: Current memory usage (RSS) in Megabytes (MB).
* ``delta_mb``: The increase in memory usage in Megabytes (MB) relative to the first recorded step ("Start"). This helps isolate the memory cost of specific operations.

Creating Custom Metrics
-----------------------

The profiler supports custom metrics through an extensible class hierarchy. You can create metrics that are collected either at the end of profiling (summary metrics) or at each checkpoint (checkpoint metrics).

Metric Types
~~~~~~~~~~~~

There are two types of metrics:

* **SummaryMetric**: Collected once when ``stop()`` is called. Use for aggregate or final values like total time or peak memory.
* **CheckpointMetric**: Collected at each ``checkpoint()`` call. Use for point-in-time measurements like current memory usage.

Creating a Custom Checkpoint Metric
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To create a custom checkpoint metric, extend the ``CheckpointMetric`` class and implement the required methods:

.. code-block:: python

    from quark.shares.profiler import (
        Profiler,
        CheckpointMetric,
        MetricContext,
    )

    class GpuMemoryMetric(CheckpointMetric):
        """Custom metric to track GPU memory usage."""

        @property
        def name(self) -> str:
            """The YAML key name for this metric."""
            return "gpu_memory_mb"

        def get_definition(self) -> str:
            """Human-readable description for the YAML comments."""
            return "GPU memory usage in MB (requires pynvml)."

        def collect(self, context: MetricContext) -> float | None:
            """Collect the metric value. Return None to skip."""
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                return info.used / (1024 * 1024)  # Convert to MB
            except Exception:
                return None  # Skip this metric if unavailable

    # Register and use the custom metric
    profiler = Profiler()
    profiler.register_metric(GpuMemoryMetric())
    profiler.start()
    profiler.checkpoint("GPU Operation")
    profiler.stop()

Creating a Custom Summary Metric
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To create a custom summary metric, extend the ``SummaryMetric`` class:

.. code-block:: python

    from quark.shares.profiler import (
        Profiler,
        SummaryMetric,
        MetricContext,
    )

    class ModelSizeMetric(SummaryMetric):
        """Custom metric to report the model size."""

        def __init__(self, model_path: str):
            self.model_path = model_path

        @property
        def name(self) -> str:
            return "model_size_mb"

        def get_definition(self) -> str:
            return "Size of the quantized model file in MB."

        def collect(self, context: MetricContext) -> float | None:
            import os
            if os.path.exists(self.model_path):
                size_bytes = os.path.getsize(self.model_path)
                return size_bytes / (1024 * 1024)
            return None

    # Register and use the custom metric
    profiler = Profiler()
    profiler.register_metric(ModelSizeMetric("output_model.onnx"))
    profiler.start()
    # ... quantization ...
    profiler.stop()

MetricContext
~~~~~~~~~~~~~

The ``MetricContext`` dataclass provides all the information a metric might need:

* ``start_time``: Unix timestamp when profiling started.
* ``end_time``: Unix timestamp when profiling stopped (only for summary metrics).
* ``base_memory``: Baseline memory in bytes recorded at start.
* ``process``: The ``psutil.Process`` object (may be None).
* ``step_name``: Name of the current checkpoint (only for checkpoint metrics).
* ``current_time``: Unix timestamp of the current checkpoint.
* ``current_memory``: Current memory usage in bytes.

Requirements
------------

The profiler requires additional dependencies.

* **psutil**: Required for fetching memory statistics.
* **PyYAML**: Recommended for writing the YAML output.

You can install these dependencies using the ``profiling`` extra:

.. code-block:: bash

    pip install .[profiling]

Or install them individually:

.. code-block:: bash

    pip install psutil PyYAML
