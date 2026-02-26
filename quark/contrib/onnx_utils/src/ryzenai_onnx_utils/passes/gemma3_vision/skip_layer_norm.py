# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""
SkipLayerNormalization pass for Gemma3 model.

Gemma3 model has 53 SkipLayerNormalization operators:
  - 1st: 4 inputs, 4 outputs
  - 53rd: 5 inputs, 1 output
  - Others (2-52): 5 inputs, 4 outputs

Processing logic:
1. Input processing:
   - Align to 5 inputs (add dummy if fewer)
   - Add 6th input eps (convert epsilon attribute to bfloat16 const)
   - Convert all inputs to bfloat16 (first 2 tensors use CastAvx, last 3 consts convert directly)

2. Output processing:
   - Keep only 1st and 4th outputs
   - Add dummy output if 4th output is missing
   - Output type is bfloat16

3. Attributes:
   - Add input_shape (shape of first input)
   - Add elf_flow (value 0)
"""

import ml_dtypes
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
    Process matched SkipLayerNormalization nodes.
    """
    domain = params.get_domain("SkipLayerNormalization")
    skip_ln = subgraph[0]

    len(skip_ln.input)
    num_outputs = len(skip_ln.output)

    new_nodes: list[onnx.NodeProto] = []
    new_tvis: list[onnx.ValueInfoProto] = []
    new_initializers: list[onnx.TensorProto] = []
    bf16_inputs: list[str] = []

    # =========================================================================
    # 1. Input Processing
    # =========================================================================
    # Original input definition (up to 5):
    #   - input[0]: 3D tensor (batch_size, sequence_length, hidden_size)
    #   - input[1]: skip - 3D tensor
    #   - input[2]: gamma - 1D tensor (hidden_size)
    #   - input[3]: beta (optional) - 1D tensor (hidden_size)
    #   - input[4]: bias (optional) - 1D tensor (hidden_size)

    # Get input_shape for attribute setting later
    input_shape = ryzenai_onnx_utils.matcher.get_shape(skip_ln.input[0], extractor)

    # Extract hidden_size from the last dimension of input[0]
    # input_shape is (batch_size, sequence_length, hidden_size)
    hidden_size = input_shape[-1]
    # Shape for optional 1D inputs (beta, bias)
    optional_input_shape = (hidden_size,)

    # Prepare input name list, align to 5 inputs
    input_names = list(skip_ln.input)

    # If fewer than 5 inputs, add dummy inputs
    # According to SkipLayerNormalization definition: beta and bias are optional
    while len(input_names) < 5:
        idx = len(input_names)
        dummy_name = f"{skip_ln.name}_dummy_input_{idx}_{pass_id}"

        # Create zero-filled dummy tensor (bfloat16)
        # beta and bias are 1D tensors with shape (hidden_size,)
        dummy_data = np.zeros(optional_input_shape, dtype=np.float32)
        dummy_tensor = ryzenai_onnx_utils.utils.float_numpy_to_bfloat_tensor(dummy_data, dummy_name)
        new_initializers.append(dummy_tensor)

        dummy_tvi = onnx.helper.make_tensor_value_info(dummy_name, onnx.TensorProto.BFLOAT16, optional_input_shape)
        new_tvis.append(dummy_tvi)

        input_names.append(dummy_name)

    # Process 5 inputs: convert to bfloat16
    # First 2 are tensors (use CastAvx), last 3 are consts (convert data directly)
    for i, inp_name in enumerate(input_names[:5]):
        # Check if it's a dummy input (already bfloat16)
        if f"_dummy_input_{i}" in inp_name:
            bf16_inputs.append(inp_name)
            continue

        if i < 2:
            # First 2 inputs are tensors, use CastAvx for type conversion
            input_cast, input_cast_tvis = cast.add_cast_dtype_to_bfloat16_auto(
                inp_name, f"{pass_id}_{i}", domain, extractor
            )
            new_nodes.extend(input_cast)
            new_tvis.extend(input_cast_tvis)
            bf16_inputs.append(input_cast[0].output[0])
        else:
            # Last 3 inputs are consts, convert initializer data to bfloat16 directly
            if is_initializer(inp_name, extractor):
                wts_name = inp_name + f"_bf16_{pass_id}"
                wts_data = get_initializer_as_numpy(inp_name, extractor)
                wts_data_bf16 = wts_data.astype(ml_dtypes.bfloat16)

                wts_tensor = onnx.helper.make_tensor(
                    wts_name,
                    onnx.TensorProto.BFLOAT16,
                    wts_data.shape,
                    wts_data_bf16.tobytes(),
                    True,  # raw=True
                )
                wts_tvi = onnx.helper.make_tensor_value_info(wts_name, onnx.TensorProto.BFLOAT16, wts_data.shape)

                new_initializers.append(wts_tensor)
                new_tvis.append(wts_tvi)
                bf16_inputs.append(wts_name)
            else:
                # If not an initializer, use CastAvx
                input_cast, input_cast_tvis = cast.add_cast_dtype_to_bfloat16_auto(
                    inp_name, f"{pass_id}_{i}", domain, extractor
                )
                new_nodes.extend(input_cast)
                new_tvis.extend(input_cast_tvis)
                bf16_inputs.append(input_cast[0].output[0])

    # Add 6th input: eps (convert epsilon attribute to bfloat16 const)
    try:
        epsilon = onnx.helper.get_node_attr_value(skip_ln, "epsilon")
    except ValueError:
        epsilon = 1e-5  # default value

    eps_name = f"eps_{pass_id}"
    eps_tensor = ryzenai_onnx_utils.utils.float_numpy_to_bfloat_tensor(np.array([epsilon], dtype=np.float32), eps_name)
    new_initializers.append(eps_tensor)
    eps_tvi = onnx.helper.make_tensor_value_info(eps_name, onnx.TensorProto.BFLOAT16, [1])
    new_tvis.append(eps_tvi)
    bf16_inputs.append(eps_name)

    # =========================================================================
    # 2. Output Processing
    # =========================================================================
    # Original output definition (up to 4):
    #   - output[0]: output - 3D tensor (required)
    #   - output[1]: mean (optional) - saved mean
    #   - output[2]: inv_std_var (optional) - saved inverse std var
    #   - output[3]: input_skip_bias_sum (optional) - sum of input + skip (+ bias)
    #
    # Keep only 1st and 4th outputs

    output_names: list[str] = []

    # 1st output (required)
    output_0_name = skip_ln.output[0]
    output_0_shape = ryzenai_onnx_utils.matcher.get_shape(output_0_name, extractor)

    output_cast_0, output_cast_0_tvis = cast.add_cast_bfloat16_to_dtype_auto(output_0_name, pass_id, domain, extractor)
    new_nodes.extend(output_cast_0)
    new_tvis.extend(output_cast_0_tvis)

    output_names.append(output_cast_0[0].input[0])

    # 4th output (input_skip_bias_sum)
    if num_outputs >= 4:
        output_3_name = skip_ln.output[3]
        output_cast_3, output_cast_3_tvis = cast.add_cast_bfloat16_to_dtype_auto(
            output_3_name, pass_id, domain, extractor
        )
        new_nodes.extend(output_cast_3)
        new_tvis.extend(output_cast_3_tvis)
        output_names.append(output_cast_3[0].input[0])
    else:
        # Missing 4th output, add dummy output
        dummy_output_name = f"{skip_ln.name}_dummy_output_3_{pass_id}"
        dummy_output_tvi = onnx.helper.make_tensor_value_info(
            dummy_output_name, onnx.TensorProto.BFLOAT16, output_0_shape
        )
        new_tvis.append(dummy_output_tvi)
        output_names.append(dummy_output_name)

    # =========================================================================
    # 3. Create new SkipLayerNormalization node
    # =========================================================================
    # Output order is changed to match the expected order of VSkipLayerNormalization
    output_names = [output_names[1], output_names[0]]
    new_skip_ln = onnx.helper.make_node(
        "VSkipLayerNormalization",
        inputs=bf16_inputs,  # 6 inputs: 5 aligned + 1 eps
        outputs=output_names,  # 2 outputs: output and input_skip_bias_sum
        name=f"SkipLayerNormalization_{pass_id}",
        domain=domain,
    )

    # =========================================================================
    # 4. Attribute Processing
    # =========================================================================
    # Add input_shape attribute
    ryzenai_onnx_utils.matcher.add_attribute(new_skip_ln, "input_shape", list(input_shape))

    # Add elf_flow attribute
    ryzenai_onnx_utils.matcher.add_attribute(new_skip_ln, "elf_flow", 0)
    ryzenai_onnx_utils.matcher.add_attribute(new_skip_ln, "enable_ctrl_pkt", 0)
    ryzenai_onnx_utils.matcher.add_attribute(new_skip_ln, "offload_npu", 1)

    new_nodes.append(new_skip_ln)

    return new_nodes, new_initializers, new_tvis


# PATTERN uses simple wildcard matching, can match any number of inputs/outputs
PATTERN = ["SkipLayerNormalization(?, ?)"]
REPLACEMENT = replacement
