.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

Quark ONNX Adapter
==================

**AMD Quark** includes a power graph transformation tool called `Quark ONNX Adapter`. It can perform graph transformation of preprocessing like constant folding, operator fusion, removal of redundant nodes, streamlining input and output nodes, and optimizing the graph structure.

.. note::

    In this release, `Quark ONNX Adapter` only supports graph transformation of preprocessing, and in the next release, it will also support graph transformation of postprocessing on quantized models. Specific optimizations for quantized models include platform-specific optimizations, such as those for deployment on NPU platforms, to enhance the implementation on specific hardware platforms.


Passes of Quark ONNX Adapter
----------------------------

Passes are the blocks of `Quark ONNX Adapter`. As shown below, it supports 20 preprocessing passes. For example **onnx_convert_bn_to_conv** is a pass name, and **convert_bn_to_conv** is its corresponding parameter.

*  **onnx_convert_bn_to_conv**:

   -  **convert_bn_to_conv**: (bool). Whether to convert BatchNormalization operations to Conv operations.

*  **onnx_convert_clip_to_relu**:

   -  **convert_clip_to_relu**: (bool). Whether to convert Clip operations to Relu operations.

*  **onnx_convert_fp16_to_fp32**:

   -  **convert_fp16_to_fp32**: (bool). Whether to convert the input model from FP16 to FP32.

*  **onnx_convert_nchw_to_nhwc**:

   -  **convert_nchw_to_nhwc**: (bool or list[str]). Whether to convert the input model from NCHW to NHWC. If setting True, conversion applies to all nodes; if providing a list of input or output names, such as ["input_1", "output_2",], shape conversion applies only to the listed inputs or outputs.

*  **onnx_convert_opset_version**:

   -  **target_opset_version**: (int). Convert opset version of the input model to the target like 21.

*  **onnx_convert_reduce_mean_to_global_avg_pool**:

   -  **convert_reduce_mean_to_global_avg_pool**: (bool). Whether to convert ReduceMean operations to GlobalAveragePool operations.

*  **onnx_convert_split_to_slice**:

   -  **convert_split_to_slice**: (bool). Whether to convert Split operations to Slice operations.

*  **onnx_copy_bias_init**:

   -  **shared_bias_op_types**: (list[str]). Specifies the node op_types to run duplicating bias initializers in the model for separate quantization use across different nodes. For example: ["Conv", "ConvTranspose", "Gemm"].

*  **onnx_copy_shared_init**:

   -  **shared_init_op_types**: (list[str]). Specifies the node op_types to run duplicating initializers in the model for separate quantization use across different nodes. For example: ["Conv", "ConvTranspose", "Gemm"].

*  **onnx_fix_shapes**:

   -  **input_output_name_shapes**: (dict[str, list[int]]). Model input/output name & input/output shapes to replace shape of. For example: {'input_1': [1, 224, 224, 3], 'input_2': [1, 96, 96, 3], 'output_1' :[1, 1000], 'output_2':[1, 10]}.

*  **onnx_fold_batch_norm_after_concat**:

   -  **fold_batch_norm_after_concat**: (bool). Whether to fold BatchNormalization operations into Conv, ConvTranspose and Gemm operations before Concat operations.

*  **onnx_fold_batch_norm**:

   -  **fold_batch_norm**: (bool). Whether to fold BatchNormalization operations into Conv, ConvTranspose and Gemm operations.

*  **onnx_fuse_gelu**:

   -  **fuse_gelu**: (bool). Whether to fuse a bunch of separate Gelu operations into a single Gelu operation.

*  **onnx_fuse_instance_norm**:

   -  **fuse_instance_norm**: (bool). Whether to fuse a bunch of separate InstanceNormalization operations into one single InstanceNormalization operation.

*  **onnx_fuse_l2_norm**:

   -  **fuse_l2_norm**: (bool). Whether to fuse a bunch of separate L2Norm operations into one single LpNormalization operation with p=2.

*  **onnx_fuse_layer_norm**:

   -  **fuse_layer_norm**: (bool). Whether to fuse a bunch of LayerNormalization operations into a single LayerNormalization operation.

*  **onnx_optimize_with_ort**:

   -  **optimize_with_ort**: (bool). Whether to optimize the input ONNX model with official ONNXRuntime.

*  **onnx_simplify**:

   -  **simplify**: (bool). Whether to simplify the input model.

*  **onnx_split_large_kernel_pool**:

   -  **split_large_kernel_pool**: (bool). Whether to split large kernel pooling operations into multiple smaller poolings.

*  **onnx_remove_input_init**:

   -  **remove_input_init**: (bool). Whether to remove initializers from the model input.

Adding New Passes
------------------

The `Quark ONNX Adapter` uses an automatic pass registration system that discovers and registers passes dynamically. To add a new pass, simply create a new Python file in the ``quark/onnx_adapter/passes/`` directory following the conventions below.

Naming Conventions
~~~~~~~~~~~~~~~~~~

**File Naming:**
The filename (without the ``.py`` extension) becomes the pass name in the registry and is used in YAML configuration files.

* Example: File ``onnx_convert_bn_to_conv.py`` → Pass name: ``onnx_convert_bn_to_conv``
* This creates a direct mapping between the implementation file and the registry name, making it easy to locate passes.
* **Important:** Files starting with ``_`` (underscore) are automatically skipped during discovery. This follows Python convention for private/internal modules. For example, ``_helper.py`` or ``__init__.py`` will not be processed as pass modules.

**Class Naming:**
Pass classes must end with ``Pass`` (e.g., ``ONNXConvertBNToConvPass``, ``ONNXSimplifyPass``).

**Important:** Only classes ending with ``Pass`` are automatically discovered and included in the module's ``__all__`` list.

Pass Implementation Requirements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. **Subclass ONNXAdapterPass:** Your pass class must inherit from ``ONNXAdapterPass``.

2. **Use the @register_pass decorator:** Apply the decorator directly to your class (no parameters needed). The decorator automatically extracts the pass name from the filename.

3. **Implement required methods:**
   * ``_default_config()``: Return a dictionary of ``PassConfigParam`` objects defining the pass configuration parameters.
   * ``_run_for_config(model, config)``: Implement the actual pass logic that transforms the ONNX model.

Example Implementation
~~~~~~~~~~~~~~~~~~~~~~

Here's a minimal example of a new pass:

.. code-block:: python

    #
    # Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
    # SPDX-License-Identifier: MIT
    #

    import onnx
    from onnx import ModelProto

    from quark.onnx_adapter.onnx_adapter_pass import ONNXAdapterPass, register_pass
    from quark.onnx_adapter.pass_config import PassConfigParam
    from quark.shares.utils.log import ScreenLogger

    logger = ScreenLogger(__name__)


    @register_pass
    class ONNXMyCustomPass(ONNXAdapterPass):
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

**File Location:** ``quark/onnx_adapter/passes/onnx_my_custom_pass.py``

**Usage in YAML:**

.. code-block:: yaml

    passes:
      onnx_my_custom_pass:
        enable_feature: true

Automatic Registration
~~~~~~~~~~~~~~~~~~~~~~

The pass registration system automatically:

* Discovers all ``.py`` files in the ``quark/onnx_adapter/passes/`` directory
* Imports each module (triggering the ``@register_pass`` decorator)
* Registers passes using the filename (without ``.py``) as the registry key
* Makes pass classes available through the ``quark.onnx_adapter.passes`` module

**No manual registration required:** Simply create your pass file with the ``@register_pass`` decorator, and it will be automatically discovered and registered when the passes module is imported.

Pattern-Based Passes
~~~~~~~~~~~~~~~~~~~~~

For passes that match and replace graph patterns, you can subclass ``PatternPass`` instead of ``ONNXAdapterPass``. Pattern passes require implementing:

* ``_pattern()``: Return a list of ``PatternConfig`` objects defining the patterns to match
* ``_run_for_pattern()``: Implement the replacement logic for matched patterns

See existing pattern-based passes like ``remove_qdq.py`` for examples.

Usage of Quark ONNX Adapter
----------------------------

The `Quark ONNX Adapter` takes a YAML file like the one shown below as input. You can include multiple passes in the same YAML file.

.. code-block:: yaml

    input_model_path: /path/to/input_model.onnx
    passes:
      onnx_convert_opset_version:
        target_opset_version: 21
      onnx_simplify:
        simplify: true
    output_model_path: /path/to/output_model.onnx

And use the following command line.

.. code-block:: bash

   quark-cli onnx-adapter demo.yaml

.. note::

    You mus set **SkipPreprocess** as True if ONNX Adapter is used before quantization. For more details about this parameter, please refer to :doc:`Full List of Quantization Config Features <onnx/appendix_full_quant_config_features>`
