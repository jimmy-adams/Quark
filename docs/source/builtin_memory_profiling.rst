Built-in Memory Profiling
=========================

Overview
--------

Quark includes a built-in memory profiler that allows users to track CPU memory usage (RSS) during the quantization process. This feature helps identify memory bottlenecks and understand the resource consumption of different quantization steps.

Unlike external tools that sample memory periodically, this built-in profiler is integrated into the Quark codebase and records memory usage at specific execution steps (e.g., "Start", "Model Loaded", "Quantization Finished"), providing a more context-aware view of memory consumption.

Enabling the Profiler
---------------------

To enable the memory profiler, simply set the environment variable ``QUARK_MEMORY_PROFILING`` to ``1`` before running your quantization script.

.. code-block:: bash

    export QUARK_MEMORY_PROFILING=1

or in Python:

.. code-block:: python

    import os
    os.environ["QUARK_MEMORY_PROFILING"] = "1"

Usage in Code
-------------

The ``MemoryProfiler`` class is a singleton that can be accessed from anywhere in the code. Ideally, it is used internally by Quark, but users can also instrument their own scripts.

.. code-block:: python

    from quark.shares.profiler import MemoryProfiler, MemoryProfileStep

    # Initialize (singleton)
    profiler = MemoryProfiler(output_path="my_memory_profile.yaml")

    # Explicit start (optional if auto-start is triggered by logging)
    profiler.start()

    # Log specific steps
    profiler.log_memory(MemoryProfileStep.PRE_PROCESS_START)
    # ... pre-process ...
    profiler.log_memory(MemoryProfileStep.PRE_PROCESS_END)

    # Stop and save results
    profiler.stop()

MemoryProfileStep Constants
---------------------------

The ``MemoryProfileStep`` class defines standard constants for memory profiling steps. These constants ensure consistency across different quantization stages.

* ``MemoryProfileStep.START``: "Start"
* ``MemoryProfileStep.MODEL_LOADED``: "Model Loaded"
* ``MemoryProfileStep.PRE_PROCESS_START``: "Pre-process Start"
* ``MemoryProfileStep.PRE_PROCESS_END``: "Pre-process End"
* ``MemoryProfileStep.CALIBRATION_START``: "Calibration Start"
* ``MemoryProfileStep.CALIBRATION_END``: "Calibration End"
* ``MemoryProfileStep.QUANTIZATION_MATMUL_NBITS_START``: "Quantization (MatMulNBits) Start"
* ``MemoryProfileStep.QUANTIZATION_MATMUL_NBITS_END``: "Quantization (MatMulNBits) End"
* ``MemoryProfileStep.QUANTIZATION_STATIC_START``: "Quantization (Static) Start"
* ``MemoryProfileStep.QUANTIZATION_STATIC_END``: "Quantization (Static) End"
* ``MemoryProfileStep.POST_PROCESS_START``: "Post-process Start"
* ``MemoryProfileStep.POST_PROCESS_END``: "Post-process End"
* ``MemoryProfileStep.FAST_FINETUNE_START``: "Fast Finetune Start"
* ``MemoryProfileStep.FAST_FINETUNE_END``: "Fast Finetune End"

Results
-------

The profiling results are saved to a YAML file (default: ``quark_memory_profile.yaml``). The file contains the total time and a list of records for each logged step.

Example Output:

.. code-block:: yaml

    total_quantization_time_seconds: 45.20
    memory_usage:
      - step: "Pre-process Start"
        timestamp: 1678886400.123
        relative_time: 0.000
        memory_mb: 150.5
        delta_mb: 0.0
      - step: "Pre-process End"
        timestamp: 1678886405.456
        relative_time: 5.333
        memory_mb: 2048.0
        delta_mb: 1897.5

Output Format Details
~~~~~~~~~~~~~~~~~~~~~

The YAML output file consists of global statistics and a detailed log of memory events.

**Global Fields:**

* ``total_quantization_time_seconds``: The total duration (in seconds) from the start to the stop of the profiler.
* ``peak_memory_mb``: The maximum Resident Set Size (RSS) memory reached by the process during the profiled session. This provides an upper bound on memory consumption.

**Memory Usage Records (``memory_usage``):**

This list contains snapshots recorded at each ``log_memory`` call.

* ``step``: A descriptive string label for the quantization step or event (e.g., "Start", "Calibrate Method").
* ``timestamp``: The absolute system timestamp (Unix epoch) of the event.
* ``relative_time_secs``: Time in seconds elapsed since the profiler started. Use this to analyze the timing of sequential steps.
* ``memory_mb``: Current memory usage (RSS) in Megabytes (MB).
* ``delta_mb``: The increase in memory usage in Megabytes (MB) relative to the first recorded step ("Start"). This helps isolate the memory cost of specific operations.

Requirements
------------

The memory profiler requires additional dependencies.

* **psutil**: Required for fetching memory statistics.
* **PyYAML**: Recommended for writing the YAML output.

You can install these dependencies using the ``profiling`` extra:

.. code-block:: bash

    pip install .[profiling]

Or install them individually:

.. code-block:: bash

    pip install psutil PyYAML
