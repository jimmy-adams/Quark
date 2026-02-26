# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
BiasGelu and FastGelu pass for Gemma3 model.

BiasGelu operator applies Gelu activation with bias addition:
  output = Gelu(input + bias)

FastGelu operator applies FastGelu activation with bias addition:
  output = FastGelu(input + bias)

Processing logic:
1. Input processing:
   - Input[0]: activation tensor (typically 3D: batch_size, seq_len, hidden_size), convert to bfloat16
   - Input[1]: bias tensor (1D: hidden_size)
     * BiasGelu: bias is float32, keep as is
     * FastGelu: bias is float16, convert to float32
   - Convert activation to bfloat16 using CastAvx

2. Output processing:
   - Output type is bfloat16
   - Cast back to original dtype if needed

3. Attributes:
   - Add enable_ctrl_pkt (value 0)
   - Add offload_npu (value 1)

4. Supported node types:
   - BiasGelu: Converts to BiasGelu node (bias: fp32 -> fp32)
   - FastGelu: Converts to BiasGelu node (bias: fp16 -> fp32)
"""

import numpy as np
import onnx

import ryzenai_onnx_utils.matcher
import ryzenai_onnx_utils.transform.cast as cast
import ryzenai_onnx_utils.utils
from ryzenai_onnx_utils.matcher import get_initializer_as_numpy, is_initializer
from ryzenai_onnx_utils.typing import PassOutputArgs


def replacement(
    extractor: onnx.utils.Extractor,
    pass_id: str,
    subgraph: list[onnx.NodeProto],
    params: ryzenai_onnx_utils.ReplaceParams,
) -> PassOutputArgs:
    """
    Process matched BiasGelu or FastGelu nodes.
    Both node types are converted to BiasGelu.
    """
    node = subgraph[0]
    node_type = node.op_type  # BiasGelu or FastGelu

    # Use BiasGelu domain for both node types
    domain = params.get_domain("BiasGelu")

    new_nodes: list[onnx.NodeProto] = []
    new_tvis: list[onnx.ValueInfoProto] = []
    new_initializers: list[onnx.TensorProto] = []
    bf16_inputs: list[str] = []

    # =========================================================================
    # 1. Input Processing
    # =========================================================================
    # Expected inputs:
    #   - input[0]: activation tensor (e.g., 3D: batch_size, seq_len, hidden_size), convert to bfloat16
    #   - input[1]: bias tensor (1D: hidden_size)
    #       * BiasGelu: bias is float32
    #       * FastGelu: bias is float16, needs conversion to float32

    if len(node.input) != 2:
        raise ValueError(f"{node_type} expects 2 inputs, got {len(node.input)}")

    # Process input[0]: activation (use CastAvx for type conversion to bfloat16)
    activation_name = node.input[0]
    activation_cast, activation_cast_tvis = cast.add_cast_dtype_to_bfloat16_auto(
        activation_name, f"{pass_id}_0", domain, extractor
    )
    new_nodes.extend(activation_cast)
    new_tvis.extend(activation_cast_tvis)
    bf16_inputs.append(activation_cast[0].output[0])

    # Process input[1]: bias
    # BiasGelu: bias is float32, keep as is
    # FastGelu: bias is float16, convert to float32
    bias_name = node.input[1]

    if node_type == "FastGelu":
        # FastGelu: bias is fp16, need to convert to fp32
        if is_initializer(bias_name, extractor):
            # Convert initializer data from float16 to float32
            bias_name_fp32 = bias_name + f"_fp32_{pass_id}"
            bias_data = get_initializer_as_numpy(bias_name, extractor)

            # Convert float16 to float32
            bias_data_fp32 = bias_data.astype(np.float32)

            bias_tensor = onnx.helper.make_tensor(
                bias_name_fp32,
                onnx.TensorProto.FLOAT,  # float32
                bias_data.shape,
                bias_data_fp32.tobytes(),
                True,  # raw=True
            )
            bias_tvi = onnx.helper.make_tensor_value_info(bias_name_fp32, onnx.TensorProto.FLOAT, bias_data.shape)

            new_initializers.append(bias_tensor)
            new_tvis.append(bias_tvi)
            bf16_inputs.append(bias_name_fp32)
        else:
            # If not an initializer, add Cast node from fp16 to fp32
            bias_cast_name = f"{bias_name}_fp32_{pass_id}"
            cast_node = onnx.helper.make_node(
                "Cast",
                inputs=[bias_name],
                outputs=[bias_cast_name],
                name=f"Cast_bias_fp16_to_fp32_{pass_id}",
                to=onnx.TensorProto.FLOAT,  # Cast to float32
            )

            # Get bias shape for TVI
            bias_shape = ryzenai_onnx_utils.matcher.get_shape(bias_name, extractor)
            bias_tvi = onnx.helper.make_tensor_value_info(bias_cast_name, onnx.TensorProto.FLOAT, bias_shape)

            new_nodes.append(cast_node)
            new_tvis.append(bias_tvi)
            bf16_inputs.append(bias_cast_name)
    else:
        # BiasGelu: bias is fp32, keep as is
        bf16_inputs.append(bias_name)

    # =========================================================================
    # 2. Output Processing
    # =========================================================================
    # BiasGelu/FastGelu has 1 output with same shape as input[0]

    if len(node.output) != 1:
        raise ValueError(f"{node_type} expects 1 output, got {len(node.output)}")

    output_name = node.output[0]
    ryzenai_onnx_utils.matcher.get_shape(output_name, extractor)

    # Create output cast from bfloat16 back to original dtype
    output_cast, output_cast_tvis = cast.add_cast_bfloat16_to_dtype_auto(output_name, pass_id, domain, extractor)
    new_nodes.extend(output_cast)
    new_tvis.extend(output_cast_tvis)

    # The BiasGelu node will output to the input of the cast node
    bias_gelu_output = output_cast[0].input[0]

    # =========================================================================
    # 3. Create new BiasGelu node
    # =========================================================================
    # Note: Both BiasGelu and FastGelu are converted to BiasGelu node
    new_bias_gelu = onnx.helper.make_node(
        "VBiasGelu",
        inputs=bf16_inputs,  # 2 inputs: activation (bf16) + bias (float32)
        outputs=[bias_gelu_output],  # 1 output (bf16)
        name=f"BiasGelu_{pass_id}",
        domain=domain,
    )

    # =========================================================================
    # 4. Attribute Processing
    # =========================================================================
    # Add enable_ctrl_pkt attribute
    op_version = params.attributes["mladf_version"]
    ryzenai_onnx_utils.matcher.add_attribute(new_bias_gelu, "op_version", op_version)
    ryzenai_onnx_utils.matcher.add_attribute(new_bias_gelu, "enable_ctrl_pkt", 0)

    # Add offload_npu attribute
    ryzenai_onnx_utils.matcher.add_attribute(new_bias_gelu, "offload_npu", 1)

    new_nodes.append(new_bias_gelu)

    return new_nodes, new_initializers, new_tvis


# PATTERN matches both BiasGelu and FastGelu nodes
# Both are converted to BiasGelu
# BiasGelu: bias is fp32 (no conversion)
# FastGelu: bias is fp16 (converted to fp32)
# Use nested list format with corresponding REPLACEMENT for each pattern
PATTERN = [["BiasGelu(?, ?)"], ["FastGelu(?, ?)"]]
REPLACEMENT = [replacement] * len(PATTERN)
