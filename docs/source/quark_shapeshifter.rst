.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

Quark Shapeshifter
==================

**AMD Quark** includes a powerful graph transformation tool called `Shapeshifter`. It provides a rich set of transformation passes for both **ONNX models** and **PyTorch models**:

* **For ONNX models:** Preprocessing passes (constant folding, operator fusion, BatchNorm folding, redundant-node removal, input/output streamlining) to prepare models before quantization, and postprocessing passes (Q/DQ cleanup, scale alignment, bfloat16 adaptation, XINT8/NPU simulation) to tailor quantized models for specific hardware deployment targets.

* **For PyTorch models:** Transformation passes (layer removal, model tracing, pre-export preparation) to optimize PyTorch models directly without converting to ONNX, enabling use cases like model structure transformations, removing inference-unnecessary layers, and preparing models for export.

The adapter supports both **file-based workflows** (loading and saving models from/to disk) and **in-memory workflows** (operating on Python objects directly) via its programmatic API.


Shapeshifter Passes
----------------------------

Shapeshifter supports two categories of passes: **ONNX passes** for transforming ONNX graph models, and **PyTorch passes** for transforming PyTorch models. All passes in a single workflow must be of the same type (all ONNX or all PyTorch).

ONNX Model Passes
~~~~~~~~~~~~~~~~~

ONNX passes operate on ONNX graph models (``onnx.ModelProto``) and include both preprocessing passes (model preparation before quantization) and postprocessing passes (quantized model optimization). Pass names use the ``onnx_`` prefix.

Preprocessing Passes
^^^^^^^^^^^^^^^^^^^^

**Operator Conversion**

*  **onnx_convert_bn_to_conv**:

   -  **convert_bn_to_conv**: (bool). Convert BatchNormalization nodes into equivalent 1×1 depthwise Conv nodes. The pass folds the BN parameters (gamma, beta, running mean, running variance) into convolution weights and bias, which can improve compatibility with downstream quantization and hardware backends that do not natively support BatchNormalization. Only 4D inputs with all required BN parameters as initializers are converted.

*  **onnx_convert_clip_to_relu**:

   -  **convert_clip_to_relu**: (bool). Replace eligible Clip nodes with Relu nodes. A Clip node is converted only when its lower bound is non-negative (min >= 0), making it functionally equivalent to Relu. The related min/max initializers or Constant nodes are automatically cleaned up. This is useful for simplifying the graph before quantization on platforms that support Relu but not Clip.

*  **onnx_convert_reduce_mean_to_global_avg_pool**:

   -  **convert_reduce_mean_to_global_avg_pool**: (bool). Replace ReduceMean nodes that operate on spatial axes [2, 3] with GlobalAveragePool nodes. This conversion targets the common pattern of spatial averaging in CNNs and can improve compatibility with hardware backends that have dedicated GlobalAveragePool support but limited ReduceMean support.

*  **onnx_convert_split_to_slice**:

   -  **convert_split_to_slice**: (bool). Replace each Split node with a sequence of equivalent Slice nodes. For each output of the original Split, a separate Slice node with explicit starts, ends, axes, and steps is created. This transformation improves compatibility with backends that support Slice but not Split, or that benefit from the more explicit slicing representation.

*  **onnx_split_large_kernel_pool**:

   -  **split_large_kernel_pool**: (bool). Split GlobalAveragePool nodes with large spatial inputs (H×W > 512) into a smaller AveragePool followed by a GlobalAveragePool. The pass factorizes the spatial dimensions to find a suitable smaller kernel size. This is necessary for certain hardware backends (e.g., NPU) that have limits on the maximum pooling kernel size.

**Operator Fusion**

*  **onnx_fuse_gelu**:

   -  **fuse_gelu**: (bool). Detect and replace multi-node GELU patterns (e.g., x * 0.5 * (1 + erf(x / sqrt(2)))) with a single Gelu operator using the ONNX Runtime graph transformer. This reduces the number of nodes in the graph, simplifies analysis, and can improve runtime performance. Requires opset version >= 20; the pass is automatically skipped for models with lower opset versions.

*  **onnx_fuse_instance_norm**:

   -  **fuse_instance_norm**: (bool). Detect and replace multi-node InstanceNormalization patterns (composed of Sub, Mul, GlobalAveragePool, Reciprocal, Sqrt, and Add nodes) with a single InstanceNormalization operator. This simplification reduces graph complexity and can improve runtime performance on backends with native InstanceNormalization support.

*  **onnx_fuse_l2_norm**:

   -  **fuse_l2_norm**: (bool). Detect and replace multi-node L2 normalization patterns (composed of ReduceSum, Sqrt, Max, Reciprocal, Unsqueeze, and Mul nodes) with a single LpNormalization operator with p=2. This fusion reduces graph complexity and makes the normalization intent explicit for backend optimizers.

*  **onnx_fuse_layer_norm**:

   -  **fuse_layer_norm**: (bool). Detect and replace multi-node LayerNormalization patterns with a single LayerNormalization operator using the ONNX Runtime graph transformer. This reduces graph complexity and enables hardware-specific optimizations for LayerNorm. Requires opset version >= 17; the pass is automatically skipped for models with lower opset versions.

**BatchNorm Folding**

*  **onnx_fold_batch_norm**:

   -  **fold_batch_norm**: (bool). Fold BatchNormalization parameters (gamma, beta, mean, variance) into the weights and bias of the preceding Conv, ConvTranspose (group=1), or Gemm (transB=1) node. The BN node is removed from the graph and its computation is absorbed into the parent operator, reducing the number of nodes and improving inference performance. This is one of the most common preprocessing optimizations for CNN models.

*  **onnx_fold_batch_norm_after_concat**:

   -  **fold_batch_norm_after_concat**: (bool). Fold BatchNormalization parameters into upstream Conv, ConvTranspose, or Gemm nodes when the BN follows a Concat operation. The pass slices the BN parameters (gamma, beta, mean, variance) by channel to match each Concat input's channel count, and folds each slice into the corresponding upstream operator. This handles the case where standard BN folding fails because a Concat sits between the Conv and BN.

**Model Format Conversion**

*  **onnx_convert_fp16_to_fp32**:

   This pass supports converting **floating-point models** and **quantized models** (models with Q/DQ nodes) both.
   -  **convert_fp16_to_fp32**: (bool). Convert all FP16 (float16) tensors in the model to FP32 (float32), including initializers, value_info, and graph I/O types. Cast nodes targeting FP16 are updated to target FP32. Certain operator types (e.g., NonMaxSuppression, TopK, Resize) are excluded from conversion by default and automatically wrapped with Cast nodes to preserve correctness.
   -  **subgraphs_to_include**: (list[list[list[str], list[str]]], optional). A list of subgraph definitions to selectively convert from FP16 to FP32. Each element is a pair ``[start_node_names, end_node_names]`` where both are lists of node names. Nodes on paths between start and end nodes are included in the conversion. If ``start_node_names`` is empty, all upstream nodes leading to the end nodes are included. If ``end_node_names`` is empty, all downstream nodes from the start nodes are included, for example: convert only the subgraph between node_1，node_2 and node_X, node_Y, node_Z you can configure it as [[["node_1", "node_2"], ["node_X", "node_Y", "node_Z"]]]. Multiple pairs result in the union of all specified subgraphs being converted, for example: convert the subgraph between node_1， node_2 and node_X, node_Y, node_Z and the subgraph between node_A and node_B, node_C, node_D you can configure it as [[["node_1", "node_2"], ["node_X", "node_Y", "node_Z"]], [["node_A", "node_B"], ["node_C", "node_D"]]]. If not provided, the entire model is converted.

*  **onnx_convert_nchw_to_nhwc**:

   -  **convert_nchw_to_nhwc**: (bool or list[str]). Convert the model's data layout from NCHW (channels-first) to NHWC (channels-last) by modifying input/output tensor shapes and inserting Transpose nodes at the boundaries. If set to True, all 4D model inputs and outputs are converted. If a list of input or output names is provided (e.g., ["input_1", "output_2"]), only the specified tensors are converted. Quantized model outputs (ending with DequantizeLinear → QuantizeLinear) are handled automatically with additional Q/DQ nodes after the Transpose.

*  **onnx_convert_opset_version**:

   -  **target_opset_version**: (int). Convert the model's ONNX opset version to the specified target version (e.g., 21) using the official ONNX version converter. This is useful when downstream tools or hardware backends require a specific opset version.

**Initializer & Shape Management**

*  **onnx_copy_bias_init**:

   -  **shared_bias_op_types**: (list[str]). Duplicate shared bias initializers for the specified operator types so that each node gets its own independent copy. This is required before per-node bias quantization: when multiple nodes (e.g., Conv, ConvTranspose, Gemm) share the same bias tensor, they must be separated to allow individual quantization parameters. For example: ["Conv", "ConvTranspose", "Gemm"].

*  **onnx_copy_shared_init**:

   -  **shared_init_op_types**: (list[str]). Duplicate all shared initializers (weights, bias, etc.) for the specified operator types so that each node gets its own independent copy. Similar to ``onnx_copy_bias_init`` but applies to all initializer inputs, not just bias. This is essential before per-node quantization when multiple operators share the same weight tensor. For example: ["Conv", "ConvTranspose", "Gemm"].

*  **onnx_fix_shapes**:

   -  **input_output_name_shapes**: (dict[str, list[int]]). Override model input and output shapes with the specified values, and infer all intermediate tensor shapes accordingly. The pass rewrites the specified input/output shapes, then runs ONNX Runtime inference with random data to determine and update all intermediate tensor shapes in the graph's value_info. This is useful when the model has dynamic shapes that need to be fixed to static shapes for deployment. For example: {'input_1': [1, 224, 224, 3], 'output_1': [1, 1000]}.

*  **onnx_remove_input_init**:

   -  **remove_input_init**: (bool). Remove initializer tensors from the model's graph input list. In older ONNX IR versions (< 4), initializers were required to also appear as graph inputs. This pass cleans up that legacy behavior by removing initializer entries from the input list while keeping the initializers themselves intact. The IR version is automatically upgraded to 7 if it is below 4.

**General Optimization**

*  **onnx_optimize_with_ort**:

   -  **optimize_with_ort**: (bool). Optimize the model using the official ONNX Runtime graph optimizer. The model is loaded into an ONNX Runtime inference session with basic graph optimization enabled, which performs standard optimizations such as constant folding, redundant node elimination, and operator fusion. The optimized model is then returned. This pass provides a convenient way to apply ONNX Runtime's built-in optimizations as a preprocessing step.

*  **onnx_simplify**:

   -  **simplify**: (bool). Simplify the model using the ``onnxslim`` library, which performs optimizations such as constant folding, elimination of Identity nodes, removal of redundant operators, and general graph cleanup. This reduces the model size and the number of nodes, making it more efficient for subsequent quantization or inference. Additional options can be provided via the optional **simplify_Options** parameter (dict), which passes keyword arguments directly to ``onnxslim.slim()``.

Postprocessing Passes
^^^^^^^^^^^^^^^^^^^^^

Postprocessing passes are applied to quantized ONNX models to optimize Q/DQ nodes and adapt them for specific hardware targets.

.. note::

    In addition to the passes listed below, the preprocessing passes **onnx_convert_nchw_to_nhwc** and **onnx_fix_shapes** can also be applied to quantized models as postprocessing steps. ``onnx_convert_nchw_to_nhwc`` automatically handles Q/DQ nodes at model outputs during layout conversion, and ``onnx_fix_shapes`` can fix dynamic shapes to static shapes for deployment on quantized models.

**Quantization Parameter Adjustment**

*  **onnx_adjust_bias_scale**:

   -  **adjust_bias_scale**: (bool). Adjust bias scales in QDQ quantized models to ensure correctness. For Conv, Gemm, and ConvTranspose nodes, the pass verifies that the bias scale equals activation scale × weights scale. When a mismatch is detected and the bias is quantized as int32, the pass rescales the bias values and updates the bias scale initializer to the correct product. This prevents quantization accuracy loss caused by inconsistent bias scaling.

*  **onnx_align_scale**:

   -  **align_scale**: (str or list[str]). Align scale and zero-point of Q/DQ nodes for selected operator types to satisfy compiler constraints for float-scale quantized models. Supported op types: "Concat", "MaxPool", "AveragePool", "GlobalAveragePool", "Pad", "Slice", "Transpose", and "Reshape". Can be a single op type name or a list (e.g., ["Concat", "MaxPool", "AveragePool", "Pad"]). For Concat, Pad, Transpose, and Reshape, the output Q/DQ parameters are copied to all inputs; for MaxPool/AveragePool/GlobalAveragePool and Slice, the input Q/DQ parameters are copied to the output. The pass iterates up to 5 rounds until no further changes occur.

*  **onnx_remove_qdq_between_op_types**:

   -  **remove_qdq_between_op_types**: (list[list[str]]). Remove redundant QuantizeLinear/DequantizeLinear node pairs between specified operator type pairs. Each entry is a list of two operator type names [upper_op, lower_op]. For each pair, the pass finds patterns where an upper_op output feeds through Q→DQ into a lower_op input, and removes the Q/DQ nodes to connect them directly. Only single-consumer DQ outputs are removed to avoid breaking other connections. For example: [["Conv", "Relu"], ["Conv", "LeakyRelu"], ["Mul", "Add"]].

**Bfloat16 Processing**

*  **onnx_insert_clip_before_bfloat16_qdq**:

   -  **insert_clip_before_bfloat16_qdq**: (bool). Insert Clip nodes before Bfloat16 activation QuantizeLinear nodes to clamp input values to the valid bfloat16 range (approximately ±3.39e38). This prevents overflow during bfloat16 quantization. The pass only targets ExtendedQuantizeLinear nodes with bfloat16 zero-point whose input is not an initializer (i.e., activation inputs).

*  **onnx_remove_bfloat16_cast**:

   -  **remove_bfloat16_cast**: (bool). Remove redundant bfloat16 Cast operations from the model graph. The pass performs three cleanups: (1) removes consecutive fp32→bf16→fp32 Cast pairs in the activation path and reconnects edges directly; (2) for weight initializers connected through fp32→bf16→fp32 Cast chains, applies the bfloat16 precision loss directly to the initializer data and removes the Cast nodes; (3) removes fp32→bf16→fp32 Cast pairs at model outputs. This simplifies models that were exported with explicit bfloat16 Cast operations.

*  **onnx_replace_bfloat16_qdq_with_cast**:

   -  **replace_bfloat16_qdq_with_cast**: (bool). Replace ExtendedQuantizeLinear/ExtendedDequantizeLinear nodes that use bfloat16 with zero-point 0 by equivalent Cast operations. For ExtendedQuantizeLinear, if the scale is not 1, a Mul node with the reciprocal of the scale is inserted before the Cast to BFLOAT16. For ExtendedDequantizeLinear, a Cast to FLOAT is created, with an optional Mul node after it if the scale is not 1. This converts custom Q/DQ nodes into standard ONNX Cast operations for broader backend compatibility.

**XINT8/NPU Adaptation**

*  **onnx_xint8_adjust**:

   -  **xint8_adjust**: (bool). Adjust XINT8 (power-of-two scale) quantize positions in the model to satisfy NPU hardware constraints. The pass runs up to 5 iterative rounds, adjusting: (1) Concat, Pool, Pad, and Slice input/output positions to be aligned; (2) shift_cut (wpos + ipos - opos) for Conv/Gemm to [0, 16]; (3) shift_bias for Conv/Gemm with bias to [min_sb, 15]; (4) shift_read for Add/Sub to [0, 7]; (5) shift_write for Add to [-7, 25] and for Mul to [0, 32]; (6) HardSigmoid input pos to [0, 15] and output pos >= 7; (7) shift_swish for Swish-pattern Mul to [0, 15]. Positions are updated by modifying Q/DQ scale initializers via scale-to-position conversion.

*  **onnx_xint8_simulate**:

   -  **xint8_simulate**: (bool). Convert selected operations into NPU-simulated equivalents for XINT8 quantized models, matching the behavior of the target NPU hardware. Specific conversions include: (1) LeakyRelu alpha rounded to NPU format (round(alpha×256)/256); (2) Sigmoid replaced with HardSigmoid; (3) HardSigmoid scaled by a NPU-specific factor; (4) AveragePool and GlobalAveragePool rescaled with kernel-dependent NPU factors; (5) ReduceMean rescaled with reduction-size-dependent factors; (6) Softmax replaced with a polynomial approximation subgraph using bfloat16; (7) InstanceNormalization replaced with a custom NPU operator; (8) Clip bounds clamped to [-128, 127]. This pass ensures the quantized model faithfully simulates NPU arithmetic during evaluation.

PyTorch Model Passes
~~~~~~~~~~~~~~~~~~~~

PyTorch passes operate on PyTorch models (any Python callable: ``torch.nn.Module``, functions, or custom callables). These passes enable direct transformations on PyTorch models without converting to ONNX. Pass names use the ``pytorch_`` prefix.

.. note::

    **New in this release:** PyTorch model support is newly added. Currently includes example passes for model optimization and pre-export preparation. More PyTorch passes will be added in future releases.

**Model Optimization**

*  **pytorch_remove_dropout**:

   -  **remove_dropout**: (bool). Remove all dropout layers (``nn.Dropout``, ``nn.Dropout2d``, ``nn.Dropout3d``) from the model by replacing them with ``nn.Identity`` layers. This is useful for pre-export preparation since dropout is typically disabled during inference anyway. The pass recursively traverses the model and replaces all dropout variants.

**Pre-Export Preparation**

*  **pytorch_trace_model**:

   -  **input_shapes**: (dict, required). Input tensor shapes for tracing. Key: input name, Value: shape as list. Example: ``{'input': [1, 3, 224, 224]}``. Multiple inputs can be specified with different names.

   -  **input_dtypes**: (dict, optional). Input tensor dtypes. Key: input name, Value: dtype string (``'float32'``, ``'float16'``, ``'int64'``, ``'int32'``, ``'float64'``). Defaults to ``float32`` if not specified for an input.

   This pass converts a PyTorch model to a TorchScript traced model using ``torch.jit.trace``. Tracing can improve inference performance and enable static analysis. The pass creates dummy inputs based on the specified shapes and dtypes, then traces the model. Useful for preparing models for deployment or ONNX export.


Adding New Passes
------------------

The `Shapeshifter` uses an automatic pass registration system that discovers and registers both ONNX and PyTorch passes dynamically. All passes (ONNX and PyTorch) are stored in a unified registry. To add a new pass, simply create a new Python file in the ``quark/shapeshifter/passes/`` directory following the conventions below.

Naming Conventions
~~~~~~~~~~~~~~~~~~

**File Naming:**
The filename (without the ``.py`` extension) becomes the pass name in the registry and is used in YAML configuration files.

* **ONNX passes:** Use ``onnx_`` prefix. Example: ``onnx_convert_bn_to_conv.py`` → Pass name: ``onnx_convert_bn_to_conv``
* **PyTorch passes:** Use ``pytorch_`` prefix. Example: ``pytorch_remove_dropout.py`` → Pass name: ``pytorch_remove_dropout``
* This creates a direct mapping between the implementation file and the registry name, making it easy to locate passes.
* **Important:** Files starting with ``_`` (underscore) are automatically skipped during discovery. This follows Python convention for private/internal modules. For example, ``_helper.py`` or ``__init__.py`` will not be processed as pass modules.

**Class Naming:**
Pass classes must end with ``Pass`` (e.g., ``ONNXConvertBNToConvPass``, ``PytorchRemoveDropoutPass``).

**Important:** Only classes ending with ``Pass`` are automatically discovered and included in the module's ``__all__`` list.

Pass Implementation Requirements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**For ONNX Passes:**

1. **Subclass ONNXPass:** Your pass class must inherit from ``ONNXPass``.

2. **Use the @register_pass decorator:** Apply the decorator directly to your class (no parameters needed). The decorator automatically extracts the pass name from the filename.

3. **Implement required methods:**
   * ``_default_config()``: Return a dictionary of ``PassConfigParam`` objects defining the pass configuration parameters.
   * ``_run_for_config(model, config)``: Implement the actual pass logic that transforms the ONNX model. Takes ``onnx.ModelProto`` and returns ``onnx.ModelProto``.

**For PyTorch Passes:**

1. **Subclass PytorchPass:** Your pass class must inherit from ``PytorchPass``.

2. **Use the @register_pass decorator:** Apply the same decorator directly to your class.

3. **Implement required methods:**
   * ``_default_config()``: Return a dictionary of ``PassConfigParam`` objects defining the pass configuration parameters.
   * ``_run_for_config(model, config)``: Implement the actual pass logic that transforms the PyTorch model. Takes any ``Callable`` (e.g., ``torch.nn.Module``) and returns a ``Callable``.

Example Implementation
~~~~~~~~~~~~~~~~~~~~~~

**Example 1: ONNX Pass**

Here's a minimal example of a new ONNX pass:

.. code-block:: python

    #
    # Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
    # SPDX-License-Identifier: MIT
    #

    import onnx
    from onnx import ModelProto

    from quark.shapeshifter.pass_base import ONNXPass, register_pass
    from quark.shapeshifter.pass_config import PassConfigParam
    from quark.common.utils.log import ScreenLogger

    logger = ScreenLogger(__name__)


    @register_pass
    class ONNXMyCustomPass(ONNXPass):
        """Description of what this pass does."""

        def _default_config(self) -> dict[str, PassConfigParam]:
            """Return the default configuration for the pass."""
            config = {
                "enable_feature": PassConfigParam(
                    type_=bool,
                    default_value=True,
                    required=True,
                    description="Whether to enable the custom feature.",
                )
            }
            config.update(self.config)
            return config

        def _run_for_config(self, model: ModelProto, config: dict[str, PassConfigParam]) -> ModelProto:
            """Run the pass logic using the provided configuration."""
            if config.get("enable_feature", {}).get("value", False):
                # Implement your pass logic here
                logger.info("Applying custom pass transformation")
                # ... transform the model ...
            return model

**File Location:** ``quark/shapeshifter/passes/onnx_my_custom_pass.py``

**Usage in YAML:**

.. code-block:: yaml

    passes:
      onnx_my_custom_pass:
        enable_feature: true

**Example 2: PyTorch Pass**

Here's a minimal example of a new PyTorch pass:

.. code-block:: python

    #
    # Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
    # SPDX-License-Identifier: MIT
    #

    from typing import Any
    import torch.nn as nn

    from quark.shapeshifter.pass_base import PytorchPass, register_pass
    from quark.shapeshifter.pass_config import PassConfigParam
    from quark.common.utils.log import ScreenLogger

    logger = ScreenLogger(__name__)


    @register_pass
    class PytorchMyCustomPass(PytorchPass):
        """Description of what this PyTorch pass does."""

        def _default_config(self) -> dict[str, PassConfigParam]:
            """Return the default configuration for the pass."""
            config = {
                "enable_feature": PassConfigParam(
                    type_=bool,
                    default_value=True,
                    required=True,
                    description="Whether to enable the custom feature.",
                )
            }
            config.update(self.config)
            return config

        def _run_for_config(self, model: Any, config: dict[str, Any]) -> Any:
            """Run the pass logic using the provided configuration."""
            if config.get("enable_feature", True):
                logger.info("Applying custom PyTorch transformation")
                # Example: Modify model structure
                # model is any callable (nn.Module, function, etc.)
                # ... transform the model ...
            return model

**File Location:** ``quark/shapeshifter/passes/pytorch_my_custom_pass.py``

**Usage in YAML:**

.. code-block:: yaml

    input_model_config:
      model_type: pytorch  # Discriminator (required in YAML)
      input_model_path: model.pt
      weights_only: false
    passes:
      pytorch_my_custom_pass:
        enable_feature: true
    output_model_path: output.pt

Automatic Registration
~~~~~~~~~~~~~~~~~~~~~~

The pass registration system automatically:

* Discovers all ``.py`` files in the ``quark/shapeshifter/passes/`` directory
* Imports each module (triggering the ``@register_pass`` decorator)
* Registers **both ONNX and PyTorch passes** in a unified registry using the filename (without ``.py``) as the registry key
* Differentiates pass types by inheritance (``ONNXPass`` vs ``PytorchPass``)
* Makes pass classes available through the ``quark.shapeshifter.passes`` module

**No manual registration required:** Simply create your pass file with the ``@register_pass`` decorator, and it will be automatically discovered and registered when the passes module is imported.

**Type Safety:** The Engine automatically validates that all configured passes match the model type (ONNX or PyTorch). Mixing ONNX and PyTorch passes in a single workflow is not allowed and will raise a ``ValueError``.

Pattern-Based Passes
~~~~~~~~~~~~~~~~~~~~~

For passes that match and replace graph patterns, you can subclass ``ONNXPatternPass`` instead of ``ONNXPass``. Pattern passes require implementing:

* ``_pattern()``: Return a list of ``ONNXPatternConfig`` objects defining the patterns to match
* ``_run_for_pattern()``: Implement the replacement logic for matched patterns

See existing pattern-based passes like ``remove_qdq.py`` for examples.

Using Shapeshifter
----------------------------

The Shapeshifter supports both CLI (file-based) and programmatic API (file-based or in-memory) workflows for both ONNX and PyTorch models.

CLI Usage (File-Based)
~~~~~~~~~~~~~~~~~~~~~~~

**Example 1: ONNX Model**

The adapter takes a YAML file as input. You can include multiple passes in the same YAML file.

.. code-block:: yaml

    input_model_config:
      input_model_path: /path/to/input_model.onnx
    passes:
      onnx_convert_opset_version:
        target_opset_version: 21
      onnx_simplify:
        simplify: true
    output_model_path: /path/to/output_model.onnx

Run with:

.. code-block:: bash

   quark-cli shapeshifter config.yaml

**Example 2: PyTorch Model (File-Based)**

.. code-block:: yaml

    input_model_config:
      model_type: pytorch  # Discriminator field (required in YAML)
      input_model_path: /path/to/model.pt
      weights_only: false  # Required for loading nn.Module objects
      map_location: cpu
    passes:
      pytorch_remove_dropout: {}
      pytorch_trace_model:
        input_shapes:
          input: [1, 3, 224, 224]
        input_dtypes:
          input: float32
    output_model_path: /path/to/output.pt

Run with:

.. code-block:: bash

   quark-cli shapeshifter config.yaml

**Model Configuration Classes**

Shapeshifter uses an inheritance-based configuration system:

.. code-block:: python

    # Base class
    class ModelConfig:
        input_model_path: Path

    # ONNX-specific
    class ONNXModelConfig(ModelConfig):
        model_type: Literal["onnx"] = "onnx"

    # PyTorch-specific
    class PytorchModelConfig(ModelConfig):
        model_type: Literal["pytorch"] = "pytorch"
        weights_only: bool = False
        map_location: str = "cpu"

**Configuration Selection:**

* Use ``ONNXModelConfig`` for ONNX models (``.onnx`` files)
* Use ``PytorchModelConfig`` for PyTorch models (``.pt``, ``.pth``, ``.bin`` files)

**In YAML:** The ``model_type`` field acts as a Pydantic discriminator. You must specify it explicitly:

.. code-block:: yaml

    # For ONNX models
    input_model_config:
      model_type: onnx
      input_model_path: model.onnx

    # For PyTorch models
    input_model_config:
      model_type: pytorch
      input_model_path: model.pt
      weights_only: false

**In Python:** Use the specific config class directly (no model_type needed):

.. code-block:: python

    # ONNX
    config = ONNXModelConfig(input_model_path=Path("model.onnx"))

    # PyTorch
    config = PytorchModelConfig(
        input_model_path=Path("model.pt"),
        weights_only=False
    )

Programmatic API Usage
~~~~~~~~~~~~~~~~~~~~~~

**Example 1: ONNX Model (File-Based)**

.. code-block:: python

    from pathlib import Path
    from quark.shapeshifter import shapeshifter, RunConfig, ONNXModelConfig

    # Create ONNX model configuration
    model_config = ONNXModelConfig(input_model_path=Path("model.onnx"))

    run_config = RunConfig(
        input_model_config=model_config,
        passes={
            "onnx_simplify": {"simplify": True},
            "onnx_fold_batch_norm": {}
        },
        output_model_path="output.onnx"
    )

    # Run shapeshifter (saves to file)
    shapeshifter(run_config)

**Example 2: PyTorch Model (File-Based)**

.. code-block:: python

    from pathlib import Path
    from quark.shapeshifter import shapeshifter, RunConfig, PytorchModelConfig

    # Create PyTorch model configuration with load settings
    model_config = PytorchModelConfig(
        input_model_path=Path("model.pt"),
        weights_only=False,  # Required for loading nn.Module objects
        map_location="cuda:0"
    )

    run_config = RunConfig(
        input_model_config=model_config,
        passes={
            "pytorch_remove_dropout": {},
            "pytorch_trace_model": {
                "input_shapes": {"input": [1, 3, 224, 224]}
            }
        },
        output_model_path="output.pt"
    )

    # Run shapeshifter (saves to file)
    shapeshifter(run_config)

**Example 3: PyTorch Model (In-Memory)**

.. code-block:: python

    import torch.nn as nn
    from quark.shapeshifter import shapeshifter, RunConfig

    # Create or load model in memory
    model = MyModel()  # Your PyTorch model (nn.Module, function, or any callable)

    # Configure passes only (no input/output paths needed)
    run_config = RunConfig(
        passes={
            "pytorch_remove_dropout": {}
        }
    )

    # Run adapter on in-memory model
    optimized_model = shapeshifter(run_config, model=model)

    # Use optimized_model for inference or further processing

**Example 4: PyTorch Model (In-Memory with Optional Save)**

.. code-block:: python

    import torch.nn as nn
    from quark.shapeshifter import shapeshifter
    from quark.shapeshifter.run_config import RunConfig

    model = MyModel()

    # Configure with output path - will return model AND save to file
    run_config = RunConfig(
        passes={"pytorch_remove_dropout": {}},
        output_model_path="optimized_model.pt"
    )

    # Returns transformed model (also saves to file)
    optimized_model = shapeshifter(run_config, model=model)

Important Notes
~~~~~~~~~~~~~~~

**For ONNX Models:**

* Set ``SkipPreprocess`` to ``True`` in quantization config if Shapeshifter is used before quantization. See :doc:`Full List of Quantization Config Features <onnx/appendix_full_quant_config_features>` for details.

**For PyTorch Models:**

* PyTorch models can be any Python callable (``torch.nn.Module``, functions, custom callables)
* Use ``PytorchModelConfig`` for file-based loading
* Configuration fields:

  * ``weights_only`` (bool, default=False): If ``True``, only load state dict (more secure). If ``False``, load full model object (required for nn.Module). Note: PyTorch 2.6+ defaults to ``True`` for security.
  * ``map_location`` (str, default="cpu"): Device to load model on (``"cpu"``, ``"cuda"``, ``"cuda:0"``, etc.)

**Pass Validation:**

* All passes in a workflow must be the same type (all ONNX or all PyTorch)
* Mixing ONNX and PyTorch passes raises a ``ValueError``
* Model type is automatically detected from the first pass's inheritance (``ONNXPass`` or ``PytorchPass``)

Architecture and Design (For Developers)
-----------------------------------------

This section provides detailed information about the Shapeshifter's internal architecture for developers who want to contribute or extend the system.

Conceptual Overview
~~~~~~~~~~~~~~~~~~~

The Shapeshifter is a **pass-based transformation framework** that applies sequential transformations to models:

1. **Input**: A model (ONNX graph or PyTorch callable)
2. **Processing**: A sequence of transformation passes
3. **Output**: An optimized/transformed model

Each **pass** is a self-contained transformation unit that:

* Takes a model as input
* Applies one specific transformation
* Returns the modified model

Passes are **composable** - they can be chained together, with each pass operating on the output of the previous one.

Core Components
~~~~~~~~~~~~~~~

**1. Configuration Classes (Type System)**

Configuration uses inheritance for type safety:

.. code-block:: python

    # Base class
    class ModelConfig(BaseModel):
        input_model_path: Path

    # ONNX-specific
    class ONNXModelConfig(ModelConfig):
        model_type: Literal["onnx"] = "onnx"

    # PyTorch-specific
    class PytorchModelConfig(ModelConfig):
        model_type: Literal["pytorch"] = "pytorch"
        weights_only: bool = False
        map_location: str = "cpu"

    # Top-level config
    class RunConfig(BaseModel):
        input_model_config: Union[ONNXModelConfig, PytorchModelConfig]
        passes: dict[str, dict[str, Any]]
        output_model_path: Optional[str]

**Design Benefits:**

* **Type detection via isinstance()**: No enum needed
* **Flat structure**: All fields at same level (no nested ``pytorch_load_config``)
* **Pydantic discriminator**: Automatic deserialization from YAML using ``model_type`` field
* **IDE-friendly**: Autocomplete and type checking work correctly

**2. Engine (Orchestrator)**

The ``Engine`` class (``quark/shapeshifter/engine.py``) orchestrates the entire transformation pipeline:

* **Responsibilities:**

  * Load passes from the unified registry
  * Detect model type from config inheritance or pass inheritance
  * Validate all passes match the model type
  * Load models (from file or use in-memory)
  * Execute passes sequentially
  * Save outputs (to file or return in-memory)

* **Key Methods:**

  * ``initialize()``: Register all passes from ``REGISTRY``
  * ``_detect_model_type_from_config()``: Check config type (``isinstance()``)
  * ``_detect_model_type_from_passes()``: Fallback - check first pass inheritance
  * ``_validate_all_passes_match_type()``: Ensure no mixing of ONNX/PyTorch passes
  * ``run(float_model=None)``: Main execution method

* **Config Handling:**

  * Accepts ``RunConfig | dict[str, Any]``
  * Converts dict to RunConfig if needed (CLI path)
  * Keeps Pydantic objects throughout (no ``model_dump()``)

**3. Pass Base Classes**

``ONNXPass`` and ``PytorchPass`` (``quark/shapeshifter/pass_base.py``, ``onnx_pass.py``, ``pytorch_pass.py``) define the pass interface:

* **Template Method Pattern:**

  .. code-block:: python

      def run(model):
          if not initialized:
              self._initialize()    # Optional setup hook
          return self._run_for_config(model, config)  # Abstract - must implement

* **Required Methods:**

  * ``_default_config()``: Return configuration schema (abstract)
  * ``_run_for_config(model, config)``: Core transformation logic (abstract)

* **Optional Hooks:**

  * ``_initialize()``: Custom initialization
  * ``validate_config()``: Configuration validation

**4. Unified Registry**

The ``REGISTRY`` dictionary (global in ``pass_base.py``) maps pass names to pass classes:

.. code-block:: python

    REGISTRY = {
        "onnx_simplify": ONNXSimplifyPass,
        "onnx_fold_batch_norm": ONNXFoldBatchNormPass,
        "pytorch_remove_dropout": PytorchRemoveDropoutPass,
        "pytorch_trace_model": PytorchTraceModelPass,
        # ... all passes
    }

* **Populated by**: ``@register_pass`` decorator during module import
* **Single registry** for both ONNX and PyTorch passes
* **Type differentiation**: By inheritance (``ONNXPass`` vs ``PytorchPass``)

**5. Auto-Registration System**

The ``@register_pass`` decorator automatically registers passes:

.. code-block:: python

    @register_pass  # Extracts "pytorch_remove_dropout" from filename
    class PytorchRemoveDropoutPass(PytorchPass):
        ...

* **Mechanism:**

  1. Decorator inspects caller's ``__file__`` attribute
  2. Extracts filename without ``.py`` extension
  3. Validates inheritance (``ONNXPass`` or ``PytorchPass``)
  4. Adds to ``REGISTRY[filename] = cls``

* **Discovery:** ``quark/shapeshifter/passes/__init__.py`` uses ``pkgutil.iter_modules()`` to import all ``.py`` files (except those starting with ``_``)

Data Flow and Execution Sequence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Scenario 1: File-Based ONNX Model (CLI)**

.. code-block:: text

    User: quark-cli shapeshifter config.yaml
      │
      ├─ 1. CLI loads YAML → dict
      ├─ 2. CLI calls shapeshifter(RunConfig)
      ├─ 3. shapeshifter() creates Engine
      ├─ 4. Engine.initialize()
      │    └─ Loads all passes from REGISTRY
      ├─ 5. Engine.run(float_model=None)
      │    │
      │    ├─ 5a. Detect model type from first pass
      │    │    └─ issubclass(PassClass, ONNXPass)? → ONNX
      │    │
      │    ├─ 5b. Validate all passes are ONNX passes
      │    │
      │    ├─ 5c. Load model: onnx.load(path)
      │    │
      │    ├─ 5d. Execute passes sequentially
      │    │    └─ For each pass:
      │    │        └─ model = pass._run_for_config(model, config)
      │    │
      │    └─ 5e. Save: onnx.save(model, output_path)
      │
      └─ 6. Return None

**Scenario 2: In-Memory PyTorch Model (Programmatic API)**

.. code-block:: text

    User Code: shapeshifter(RunConfig, model=my_model)
      │
      ├─ 1. shapeshifter() creates Engine
      ├─ 2. Engine.initialize()
      ├─ 3. Engine.run(float_model=my_model)
      │    │
      │    ├─ 3a. Detect model type from passes
      │    │    └─ issubclass(PassClass, PytorchPass)? → PYTORCH
      │    │
      │    ├─ 3b. Validate all passes are PyTorch passes
      │    │
      │    ├─ 3c. Skip loading (model provided)
      │    │
      │    ├─ 3d. Execute passes
      │    │    └─ For each pass:
      │    │        └─ model = pass._run_for_config(model, config)
      │    │
      │    └─ 3e. Return transformed model
      │
      └─ 4. User receives optimized model

Model Type Detection
~~~~~~~~~~~~~~~~~~~~

The Engine determines whether to use ONNX or PyTorch workflow using a two-step process:

**Step 1: Check input_model_config type (preferred)**

.. code-block:: python

    # In Engine._detect_model_type_from_config()
    if isinstance(self._config.input_model_config, PytorchModelConfig):
        return PytorchModelConfig  # ✓ PyTorch workflow
    elif isinstance(self._config.input_model_config, ONNXModelConfig):
        return ONNXModelConfig  # ✓ ONNX workflow

**Step 2: Fallback to pass inheritance (for in-memory workflows)**

.. code-block:: python

    # In Engine._detect_model_type_from_passes()
    first_pass_cls = registry["pytorch_remove_dropout"]

    if issubclass(first_pass_cls, ONNXPass):
        return ONNXModelConfig
    elif issubclass(first_pass_cls, PytorchPass):
        return PytorchModelConfig  # ✓ Returns config class, not enum

**Key Design:**
- No ``ModelType`` enum needed - uses config class types directly
- Type detection via ``isinstance()`` checks (Pythonic)
- Config class (``ONNXModelConfig`` vs ``PytorchModelConfig``) carries type information

**Validation:** All subsequent passes must match the detected type, otherwise ``ValueError`` is raised.

Design Patterns
~~~~~~~~~~~~~~~

**1. Registry Pattern**

* **Where**: ``REGISTRY`` dict + ``@register_pass`` decorator
* **Purpose**: Decouple pass discovery from Engine
* **Benefit**: Passes auto-register on import; no manual registration

**2. Template Method Pattern**

* **Where**: ``run()`` method in base classes
* **Purpose**: Define algorithm skeleton, let subclasses fill details
* **Flow**: ``initialize() → validate() → _run_for_config()`` (abstract)

**3. Strategy Pattern**

* **Where**: Pass selection and execution
* **Purpose**: Swap transformation algorithms at runtime
* **Mechanism**: Config specifies which passes to use

**4. Decorator Pattern**

* **Where**: ``@register_pass``
* **Purpose**: Add registration behavior to classes
* **Benefit**: Clean syntax, automatic registration

Key Design Decisions
~~~~~~~~~~~~~~~~~~~~

**Decision 1: Unified Registry**

* **Rationale**: Simplifies engine logic; type checking via inheritance
* **Trade-off**: Requires careful validation to prevent mixing ONNX/PyTorch passes
* **Implementation**: Single ``REGISTRY`` dict, differentiation by ``issubclass()`` check

**Decision 2: Inheritance-Based Configuration**

* **Rationale**: Type safety via polymorphism; no enums needed; flat config structure
* **Trade-off**: Requires discriminator field in YAML; more classes to understand
* **Implementation**: ``ONNXModelConfig`` and ``PytorchModelConfig`` inherit from ``ModelConfig``
* **Benefits**: ``isinstance()`` checks, IDE autocomplete, Pydantic validation throughout

**Decision 3: Model Type Detection Strategy**

* **Primary**: Check ``isinstance(config.input_model_config, PytorchModelConfig)``
* **Fallback**: Inspect first pass inheritance (for in-memory workflows without config)
* **Rationale**: Config type is authoritative source of truth when available
* **Trade-off**: Mixing passes still not allowed (validated separately)

**Decision 4: Pydantic Throughout (No Dict Conversion)**

* **Rationale**: Keep type information; enable validation; improve developer experience
* **Implementation**:
  * API: Pass ``RunConfig`` directly to Engine
  * Engine: Accept ``RunConfig | dict``, convert dict→RunConfig if needed (CLI path)
  * All access via object attributes: ``config.passes`` not ``config["passes"]``
* **Benefits**: Type safety, IDE autocomplete, Pydantic validation active

**Decision 5: File-Based + In-Memory Support**

* **Rationale**:

  * CLI needs file-based (can't pass Python objects in YAML)
  * Programmatic API benefits from in-memory (no I/O overhead)

* **Implementation**: ``run(float_model=None)`` - if ``None``, load from file

**Decision 6: Callable Type for PyTorch Models**

* **Rationale**: Maximum flexibility (``nn.Module``, functions, custom callables)
* **Trade-off**: Less type safety; runtime errors if not actually callable
* **Validation**: Check ``callable(model)`` when loading from file

Extension Points
~~~~~~~~~~~~~~~~

**Adding a New Pass Type:**

If you need a specialized pass type (e.g., pattern-based passes for PyTorch):

1. Create new base class extending ``PytorchPass``
2. Implement specialized methods (e.g., ``_pattern()``, ``_run_for_pattern()``)
3. Use ``@register_pass`` decorator - it works with any base class

**Example: ONNXPatternPass for ONNX**

.. code-block:: python

    class ONNXPatternPass(ONNXPass):
        @abstractmethod
        def _pattern(self) -> list[ONNXPatternConfig]:
            """Define patterns to match."""
            pass

        @abstractmethod
        def _run_for_pattern(self, subgraph, config):
            """Replace matched pattern."""
            pass

        def _run_for_config(self, model, config):
            # Common pattern matching logic
            for pattern in self._pattern():
                # Find and replace patterns...
            return model

**Custom Model Loaders:**

To support new model formats (e.g., HuggingFace):

1. Extend ``PyTorchLoadConfig`` with new fields
2. Add loading logic in ``Engine._load_pytorch_model()``
3. Check new config field and call custom loader

Performance Considerations
~~~~~~~~~~~~~~~~~~~~~~~~~~

**Pass Execution Order:**

* Passes execute sequentially in the order specified in config
* Each pass receives the output of the previous pass
* No parallel execution (intentional - ensures deterministic results)

**Memory Management:**

* ONNX models: Entire graph loaded into memory
* PyTorch models: Model weights loaded into specified device (``map_location``)
* In-memory mode: No I/O overhead between passes

**Optimization Tips:**

* Place fast passes first (fail fast on validation errors)
* Group related passes together (e.g., all BatchNorm folding)
* Use ``onnx_simplify`` early to reduce graph size for subsequent passes

Testing Strategy
~~~~~~~~~~~~~~~~

**Unit Tests:**

* Test each pass independently with minimal models
* Verify transformation correctness
* Check edge cases (empty models, unsupported ops, etc.)

**Integration Tests:**

* Test full workflows (multiple passes)
* Test both CLI and programmatic API
* Test file-based and in-memory modes
* Verify pass validation (mixing ONNX/PyTorch should fail)

**Example Test Pattern:**

.. code-block:: python

    @use_temporary_directory
    def test_pytorch_pass(self, tmpdir):
        model = SimpleModel()
        model_path = tmpdir / "model.pt"
        torch.save(model, model_path)

        config = {
            "input_model_config": {"input_model_path": str(model_path)},
            "passes": {"pytorch_remove_dropout": {}},
            "output_model_path": str(tmpdir / "output.pt")
        }

        cli(["shapeshifter", str(config_path)])

        output_model = torch.load(tmpdir / "output.pt")
        assert not has_dropout(output_model)

Troubleshooting
~~~~~~~~~~~~~~~

**Common Issues:**

1. **"Pass not registered" error:**

   * Ensure filename matches pass name in config
   * Check file doesn't start with ``_``
   * Verify ``@register_pass`` decorator is applied

2. **"Not a PyTorch/ONNX pass" error:**

   * You're mixing ONNX and PyTorch passes
   * All passes must match the model type
   * Check inheritance of each pass class

3. **"Model is not callable" error:**

   * PyTorch checkpoint doesn't contain a callable
   * Try setting ``weights_only: false`` in ``pytorch_load_config``
   * Ensure you saved the full model, not just state dict

4. **Import errors during pass discovery:**

   * Check pass file for syntax errors
   * Ensure all dependencies are installed
   * Check logs for specific import error message

Further Reading
~~~~~~~~~~~~~~~

* **Source Code:**

  * ``quark/shapeshifter/engine.py`` - Main orchestration logic
  * ``quark/shapeshifter/onnx_adapter_pass.py`` - Base classes and registration
  * ``quark/shapeshifter/passes/`` - All pass implementations
  * ``quark/shapeshifter/api.py`` - Programmatic API entry point

* **Related Documentation:**

  * :doc:`Full List of Quantization Config Features <onnx/appendix_full_quant_config_features>`
  * Quark PyTorch Quantization Guide
  * Quark ONNX Quantization Guide
