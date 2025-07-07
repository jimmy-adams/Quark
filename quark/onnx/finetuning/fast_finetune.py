#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from quark.shares.utils.log import ScreenLogger
import numpy as np
import onnx
import os
from quark.onnx.finetuning.onnx_subgraph import Subgraph
from quark.onnx.finetuning.torch_utils import optimize_module, setup_seed
from quark.onnx.finetuning.onnx_evaluate import inference_model, average_L2
from tqdm import tqdm
from pathlib import Path
from typing import Any, Optional, Union
import time

logger = ScreenLogger(__name__)


def fast_finetune(float_model: Union[str, Path, onnx.ModelProto], quant_model: Union[str, Path, onnx.ModelProto],
                  use_external_data_format: bool, data_reader: Any, extra_options: Any) -> Any:
    """ Fast finetune the quantized model to improving its accracy."""

    def _update_optimized_param(qmodel: Any, param_name: str, opt_param: Any) -> Any:
        for init in qmodel.graph.initializer:
            if init.name != param_name or opt_param is None:
                continue

            ori_param = onnx.numpy_helper.to_array(init)
            opt_param = opt_param.astype(ori_param.dtype)
            new_init = onnx.numpy_helper.from_array(opt_param, name=param_name)
            init.CopyFrom(new_init)

            return ori_param
        return None

    selective_update = extra_options.get('FastFinetune', {}).get('SelectiveUpdate', False)
    data_size = extra_options.get('FastFinetune', {}).get('DataSize', None)
    output_index = extra_options.get('FastFinetune', {}).get('OutputIndex', None)
    ref_model_path = extra_options.get('FastFinetune', {}).get('RefModelPath', None)

    if ref_model_path is not None and isinstance(ref_model_path, str) and os.path.exists(ref_model_path):
        reference_model = onnx.load(ref_model_path)
    else:
        reference_model = float_model if isinstance(float_model, onnx.ModelProto) else onnx.load(float_model)

    if selective_update:
        float_results = inference_model(reference_model, data_reader, data_size, output_index)
        quant_results = inference_model(quant_model, data_reader, data_size, output_index)
        l2_distance = average_L2(float_results, quant_results)
        logger.info(f"Selective update for fast finetune, initial average L2 distance {l2_distance}")

    # Fix the seed to guarantee that finetuned model could be reproduced
    fixed_seed = extra_options.get('FastFinetune', {}).get('FixedSeed', 1705472343)
    setup_seed(fixed_seed)

    logger.info(f"Start running fast finetune with seed {fixed_seed} ...")
    sg = Subgraph(reference_model, quant_model, use_external_data_format, data_reader, extra_options)

    assert len(sg.subgraph_qmodel_list) == len(sg.subgraph_fmodel_list) == len(
        sg.f_weight_list), "The quantized model or float model has an incorrect number of subgraphs"

    onnx_inference_time = 0.0
    torch_training_time = 0.0

    # TODO: MUL GEMM shape

    for i, module in tqdm(enumerate(sg.subgraph_qmodel_list), total=len(sg.subgraph_qmodel_list)):
        # Prepare input and output data for fast finetune
        start_time = time.perf_counter()
        if sg.mem_opt_level == 2:
            # This is an ultimate memory optimization strategy, it calculates the groundtruth of the module on-site,
            # and all data will be saved to disk and loaded in mini-batches durning training
            f_input_data, f_output_data = sg.get_f_input_output_data(i)
            q_input_data = sg.get_q_input_data(i)

            # Please note that the return value of the function will be a list containing the absolute paths of the files
            if not len(f_input_data) == len(q_input_data):
                logger.warning("The data from float model does not match the quantity with the quantized model")
                continue
        else:
            # In this case, all data are in CPU memory
            if sg.mem_opt_level == 1:
                # Compute layer-by-layer, need more time
                f_input_data, f_output_data = map(np.array, sg.get_f_input_output_data(i))
            else:
                # Infer once and cache all, need more memory
                f_input_data = np.array(sg.f_input_data_list[i])
                f_output_data = np.array(sg.f_output_data_list[i])

            if not sg.parallel:
                # Compute layer-by-layer (sequential fine-tuning), slower but more accurate
                q_input_data = np.array(sg.get_q_input_data(i))
            else:
                # Infer once (parallel fine-tuning), faster but hurt the accuracy
                q_input_data = np.array(sg.q_input_data_list[i])

            # The following transformations require the arrays to expand one dimension before 'batch' dim
            f_input_data = f_input_data.reshape((-1, *f_input_data.shape[2:]))
            f_output_data = f_output_data.reshape((-1, *f_output_data.shape[2:]))
            q_input_data = q_input_data.reshape((-1, *q_input_data.shape[2:]))
            if not q_input_data.shape == f_input_data.shape:
                logger.warning(f"Input shape for quantized module {q_input_data.shape} "
                               f"is different with the float module {f_input_data.shape}. "
                               "Skip this module.")
                continue
        end_time = time.perf_counter()
        onnx_inference_time += (end_time - start_time)

        # Optimize weight and bias for this module
        f_weight = np.array(sg.f_weight_list[i])
        f_bias = None if sg.f_bias_list[i] is None else np.array(sg.f_bias_list[i]).reshape(-1)

        # Optimize this module
        try:
            start_time = time.perf_counter()
            opt_weight, opt_bias = optimize_module(module, f_weight, f_bias, q_input_data, f_input_data, f_output_data,
                                                   extra_options)
            end_time = time.perf_counter()
            torch_training_time += (end_time - start_time)
        except RuntimeError as e:
            logger.warning(f"Optimize #{i} module failed due to encountering RuntimeError: {e} ")
            continue
        except Exception as e:
            logger.warning(f"Optimize #{i} module failed due to encountering unsupported ops or OOM: {e}")
            continue

        # Update the module's weight and bias
        ori_weight: onnx.TensorProto = _update_optimized_param(sg.qmodel, sg.q_weight_name_list[i], opt_weight)
        ori_bias: Optional[onnx.TensorProto] = _update_optimized_param(sg.qmodel, sg.q_bias_name_list[i], opt_bias)

        # If the L2 distance increased, restore the weight and bias
        if selective_update:
            quant_results = inference_model(sg.qmodel, data_reader, data_size, output_index)
            l2_distance_new = average_L2(float_results, quant_results)

            if l2_distance_new < l2_distance:
                logger.info(f"The average L2 distance is from {l2_distance} to {l2_distance_new}.")
                l2_distance = l2_distance_new
            else:
                logger.info(f"The average L2 distance is from {l2_distance} to {l2_distance_new},"
                            " the optimized weight and bias will be dropped.")
                _update_optimized_param(sg.qmodel, sg.q_weight_name_list[i], ori_weight)
                _update_optimized_param(sg.qmodel, sg.q_bias_name_list[i], ori_bias)

    logger.info(f"ONNX inference costs {onnx_inference_time:.1f}s and Torch training costs {torch_training_time:.1f}s")
    finetuned_model = sg.convert_qmodel_batch_size() if sg.dynamic_batch else sg.qmodel

    logger.info(f"Finished running fast finetune for {len(sg.subgraph_qmodel_list)} modules.")
    sg.clean_up()

    return finetuned_model
